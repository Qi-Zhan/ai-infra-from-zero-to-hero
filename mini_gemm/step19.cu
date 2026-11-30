#include <cuda_runtime.h>
#include <cuComplex.h>
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <mma.h>

#include <algorithm>
#include <unistd.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace wmma = nvcuda::wmma;

static void check_cuda(cudaError_t status, const char* expr, int line) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "CUDA line %d: %s: %s\n",
                     line, expr, cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}

static void check_cublas(cublasStatus_t status, const char* expr, int line) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "cuBLAS line %d: %s: status=%d\n",
                     line, expr, static_cast<int>(status));
        std::exit(EXIT_FAILURE);
    }
}

#define CUDA_CHECK(expr) check_cuda((expr), #expr, __LINE__)
#define BLAS_CHECK(expr) check_cublas((expr), #expr, __LINE__)

// Prepare row-major BT [K,N] from row-major B [N,K].
// Contract: BT[k,n] = B[n,k]. One thread copies one element.
__global__ void transpose_B(const half* B, half* BT, int N, int K) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    const int n = blockIdx.y * blockDim.y + threadIdx.y;
    if (n >= N || k >= K) return;

    const size_t b_index = static_cast<size_t>(n) * K + k;
    const size_t bt_index = static_cast<size_t>(k) * N + n;
    BT[bt_index] = B[b_index];
}

// Completed step 7 baseline: scalar cooperative copies into shared memory.
__global__ void gemm_wmma(const half* A, const half* BT, half* C,
                          int M, int N, int K) {
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int BK = 16;
    constexpr int THREADS = 16 * 16;
    constexpr int LD_A = BK + 8;
    constexpr int LD_BT = BN + 8;

    // WMMA half leading dimensions must be multiples of 8.
    // Logical A/BT tiles stay [64][16] and [16][64]. Eight-half padding
    // makes the physical row strides 24 and 72, both multiples of eight.
    __shared__ __align__(32) half sA[BM][LD_A];
    __shared__ __align__(32) half sBT[BK][LD_BT];
    // Materialize the distributed float result, then convert/store valid outputs.
    __shared__ __align__(32) float sC[BM][BN];

    const int tid = threadIdx.y * blockDim.x + threadIdx.x;
    const int warp_id = tid / 32;
    const int warp_m = warp_id / 4;
    const int warp_n = warp_id % 4;
    const int warp_row = warp_m * 32;
    const int warp_col = warp_n * 16;
    const int m_base = blockIdx.y * BM;
    const int n_base = blockIdx.x * BN;
    const half zero = __float2half_rn(0.0f);

    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_top, a_bottom;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b_frag;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_top, c_bottom;
    wmma::fill_fragment(c_top, 0.0f);
    wmma::fill_fragment(c_bottom, 0.0f);

    for (int k_base = 0; k_base < K; k_base += BK) {
        #pragma unroll
        for (int part = 0; part < BM * BK / THREADS; ++part) {
            const int index = tid + part * THREADS;
            const int row = index / BK;
            const int col = index % BK;
            const int gm = m_base + row;
            const int gk = k_base + col;
            sA[row][col] = (gm < M && gk < K)
                ? A[static_cast<size_t>(gm) * K + gk] : zero;
        }
        #pragma unroll
        for (int part = 0; part < BK * BN / THREADS; ++part) {
            const int index = tid + part * THREADS;
            const int row = index / BN;
            const int col = index % BN;
            const int gk = k_base + row;
            const int gn = n_base + col;
            sBT[row][col] = (gk < K && gn < N)
                ? BT[static_cast<size_t>(gk) * N + gn] : zero;
        }
        __syncthreads();  // Publish both shared input tiles to all eight warps.

        // All lanes in one warp pass the same tile pointers and strides.
        wmma::load_matrix_sync(a_top, &sA[warp_row][0] , LD_A);
        wmma::load_matrix_sync(a_bottom, &sA[warp_row + 16][0] , LD_A);
        wmma::load_matrix_sync(b_frag, &sBT[0][warp_col], LD_BT);
        wmma::mma_sync(c_top, a_top, b_frag, c_top);
        wmma::mma_sync(c_bottom, a_bottom, b_frag, c_bottom);

        __syncthreads();  // All warps finish consuming this input tile before reuse.
    }

    // Each warp stores two disjoint 16x16 float tiles, with sC row stride BN.
    wmma::store_matrix_sync(&sC[warp_row][warp_col],
                             c_top, BN, wmma::mem_row_major);
    wmma::store_matrix_sync(&sC[warp_row + 16][warp_col],
                             c_bottom, BN, wmma::mem_row_major);
    __syncthreads();  // Publish sC before threads cooperatively read/convert it.

    #pragma unroll
    for (int part = 0; part < BM * BN / THREADS; ++part) {
        const int index = tid + part * THREADS;
        const int row = index / BN;
        const int col = index % BN;
        const int gm = m_base + row;
        const int gn = n_base + col;
        if (gm < M && gn < N)
            C[static_cast<size_t>(gm) * N + gn] = __float2half_rn(sC[row][col]);
    }
}

// Step 9 hardware helpers: SM80 PTX, one 16-byte copy per issuing thread.
// .cg requests L2 caching while bypassing the L1 data cache.
// dst points into shared memory; src points into global memory, both 16B-aligned.
__device__ __forceinline__ void copy16_async(half* dst, const half* src) {
    // PTX shared operands use a shared-space address, not the generic C++ pointer.
    const unsigned int shared_addr =
        static_cast<unsigned int>(__cvta_generic_to_shared(dst));
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16;\n"
        :
        : "r"(shared_addr), "l"(src)
        : "memory");
}

__device__ __forceinline__ void cp_async_commit_group() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

__device__ __forceinline__ void cp_async_wait_group0() {
    // Wait for all previously committed groups of this executing thread.
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
}

// Allow the latest committed group to remain pending; all older groups complete.
__device__ __forceinline__ void cp_async_wait_group1() {
    asm volatile("cp.async.wait_group 1;\n" ::: "memory");
}

__device__ __forceinline__ void cp_async_wait_group2() {
    asm volatile("cp.async.wait_group 2;\n" ::: "memory");
}

// CTA128x128/K32 still has 512 A vectors and 512 BT vectors.
// Block(16,16) has 256 threads. Each thread handles TWO vector ids in each
// input tile: the first pass covers ids 0..255, the second covers 256..511.
// Commit both passes together as one per-thread stage group in the caller.
__device__ __forceinline__ void prefetch_k32_cta128_256_async(
    const half* A,const half* BT,half* stage_A,half* stage_BT,
    int tid,int m_base,int n_base,int k_base,int M,int N,int K) {
    constexpr int BK=32,BN=128,VEC=8,LD_A=40,LD_BT=136,THREADS=256;
    const half zero=__float2half_rn(0.0f);
    #pragma unroll
    for (int part=0;part<2;++part) {
        const int vector_id=tid+part*THREADS;
        const int ar=vector_id/(BK/VEC), ac=(vector_id%(BK/VEC))*VEC;
        const int gm=m_base+ar, gka=k_base+ac;
        half* dst_A=stage_A+ar*LD_A+ac;
        if (gm<M && gka+VEC<=K) {
            copy16_async(dst_A,A+static_cast<size_t>(gm)*K+gka);
        } else {
            #pragma unroll
            for (int i=0;i<VEC;++i) dst_A[i]=zero;
        }
        const int br=vector_id/(BN/VEC), bc=(vector_id%(BN/VEC))*VEC;
        const int gkb=k_base+br, gn=n_base+bc;
        half* dst_BT=stage_BT+br*LD_BT+bc;
        if (gkb<K && gn+VEC<=N) {
            copy16_async(dst_BT,BT+static_cast<size_t>(gkb)*N+gn);
        } else {
            #pragma unroll
            for (int i=0;i<VEC;++i) dst_BT[i]=zero;
        }
    }
}

// Step18_s4 measured control: requires materialized BT.
__global__ __launch_bounds__(256,2) void gemm_wmma_cta128_warp64x32_s4(const half* A, const half* BT, half* C,
                                     int M, int N, int K) {
    constexpr int BM=128, BN=128, BK=32;
    constexpr int THREADS=16*16;
    constexpr int LD_A=40, LD_BT=136;
    // Input tiles and output scratch are used in disjoint phases.
    // Keep their original element pitches; overlay only their backing storage.
    struct InputStorage {
        half sA[4][BM][LD_A];
        half sBT[4][BK][LD_BT];
    };
    union SharedStorage {
        InputStorage input;
        float output[BM][BN];
    };
    static_assert(sizeof(InputStorage)==75776, "Unexpected input-storage padding");
    static_assert(sizeof(SharedStorage)==75776, "Unexpected shared-storage size");
    // Four padded input stages determine the 74 KiB union. Use dynamic
    // shared memory plus the host opt-in for allocations above 48 KiB.
    extern __shared__ __align__(32) unsigned char shared_bytes[];
    SharedStorage& storage=*reinterpret_cast<SharedStorage*>(shared_bytes);
    auto& sA=storage.input.sA;
    auto& sBT=storage.input.sBT;

    const int tid=threadIdx.y*blockDim.x+threadIdx.x;
    const int warp_id=tid/32;
    const int warp_m=warp_id/4;
    const int warp_n=warp_id%4;
    const int warp_row=warp_m*64;
    const int warp_col=warp_n*32;
    const int m_base=blockIdx.y*BM;
    const int n_base=blockIdx.x*BN;

    wmma::fragment<wmma::matrix_a,16,16,16,half,wmma::row_major> a_frag[4];
    wmma::fragment<wmma::matrix_b,16,16,16,half,wmma::row_major> b_frag[2];
    wmma::fragment<wmma::accumulator,16,16,16,float> c_frag[4][2];
    #pragma unroll
    for (int i=0;i<4;++i) {
        #pragma unroll
        for (int j=0;j<2;++j) wmma::fill_fragment(c_frag[i][j],0.0f);
    }

    const int tiles=(K+BK-1)/BK;
    // Start up to three groups; wait only for tile 0.
    for (int t=0;t<3 && t<tiles;++t) {
        prefetch_k32_cta128_256_async(A,BT,&sA[t][0][0],&sBT[t][0][0],
                                     tid,m_base,n_base,t*BK,M,N,K);
        cp_async_commit_group();
    }
    if (tiles>=3) cp_async_wait_group2();
    else if (tiles==2) cp_async_wait_group1();
    else cp_async_wait_group0();
    __syncthreads();

    int read_buf=0;
    for (int k_base=0;k_base<K;k_base+=BK) {
        const int far_k=k_base+3*BK;
        const bool has_far=far_k<K;
        const bool has_next=k_base+BK<K;

        // Fourth slot: (read_buf+3)%4, released at the preceding boundary.
        // This slot was released at an earlier CTA boundary.
        if (has_far) {
            const int far_buf=(read_buf==0) ? 3 : read_buf-1;
            prefetch_k32_cta128_256_async(A,BT,&sA[far_buf][0][0],&sBT[far_buf][0][0],
                               tid,m_base,n_base,far_k,M,N,K);
            cp_async_commit_group();
        }

        // One ready K32 stage supplies TWO K16 WMMA steps.
        // C accumulators stay live across both steps and all outer stages.
        #pragma unroll
        for (int mma_step=0;mma_step<BK/16;++mma_step) {
            const int frag_k=mma_step*16; // Local K start: 0, then 16.
            // Four A fragments and two B fragments support eight WMMA calls.
            // Reuse each A across both output-column tiles, and each B across
            // all four output-row tiles. All indices are uniform within a warp.
            #pragma unroll
            for (int i=0;i<4;++i)
                wmma::load_matrix_sync(a_frag[i],&sA[read_buf][warp_row+i*16][frag_k],LD_A);
            #pragma unroll
            for (int j=0;j<2;++j)
                wmma::load_matrix_sync(b_frag[j],&sBT[read_buf][frag_k][warp_col+j*16],LD_BT);
            #pragma unroll
            for (int i=0;i<4;++i) {
                #pragma unroll
                for (int j=0;j<2;++j)
                    wmma::mma_sync(c_frag[i][j],a_frag[i],b_frag[j],c_frag[i][j]);
            }
        }

        if (has_next) {
            // Retain exactly the newer groups; drain progressively at the tail.
            if (k_base+3*BK<K) cp_async_wait_group2();
            else if (k_base+2*BK<K) cp_async_wait_group1();
            else cp_async_wait_group0();
        }
        // Publish the next tile and release the current input slot for future reuse.
        __syncthreads();
        read_buf=(read_buf==3) ? 0 : read_buf+1;
    }

    // The final loop boundary has completed before this phase starts:
    // - all threads drained their cp.async groups;
    // - all warps finished reading the last A/BT stage.
    // C accumulators are still held in registers, so input bytes can be reused.
    auto& sC=storage.output;
    #pragma unroll
    for (int i=0;i<4;++i) {
        #pragma unroll
        for (int j=0;j<2;++j)
            wmma::store_matrix_sync(&sC[warp_row+i*16][warp_col+j*16],
                                   c_frag[i][j],BN,wmma::mem_row_major);
    }
    __syncthreads();
    #pragma unroll
    for (int part=0;part<BM*BN/THREADS;++part) {
        const int index=tid+part*THREADS;
        const int row=index/BN;
        const int col=index%BN;
        const int gm=m_base+row;
        const int gn=n_base+col;
        if (gm<M && gn<N)
            C[static_cast<size_t>(gm)*N+gn]=__float2half_rn(sC[row][col]);
    }
}

// A and original B both have contiguous K rows. Each thread copies two
// 16B vectors per operand; the caller commits all four copies as one group.
// B is stored physically as [n][k], viewed by WMMA as column-major [k][n].
__device__ __forceinline__ void prefetch_k32_direct_b_async(
    const half* A,const half* B,half* stage_A,half* stage_B,
    int tid,int m_base,int n_base,int k_base,int M,int N,int K) {
    constexpr int BK=32,VEC=8,LD=40,THREADS=256;
    const half zero=__float2half_rn(0.0f);
    #pragma unroll
    for (int part=0;part<2;++part) {
        const int vector_id=tid+part*THREADS;
        const int row=vector_id/(BK/VEC), col=(vector_id%(BK/VEC))*VEC;
        const int gm=m_base+row, gn=n_base+row, gk=k_base+col;
        half* dst_A=stage_A+row*LD+col;
        half* dst_B=stage_B+row*LD+col;
        if (gm<M && gk+VEC<=K && K%VEC==0) {
            copy16_async(dst_A,A+static_cast<size_t>(gm)*K+gk);
        } else {
            #pragma unroll
            for (int i=0;i<VEC;++i)
                dst_A[i]=(gm<M && gk+i<K) ? A[static_cast<size_t>(gm)*K+gk+i] : zero;
        }
        if (gn<N && gk+VEC<=K && K%VEC==0) {
            copy16_async(dst_B,B+static_cast<size_t>(gn)*K+gk);
        } else {
            #pragma unroll
            for (int i=0;i<VEC;++i)
                dst_B[i]=(gn<N && gk+i<K) ? B[static_cast<size_t>(gn)*K+gk+i] : zero;
        }
    }
}

// Step19: same computation and ring; read original B using a col-major view.
__global__ __launch_bounds__(256,2) void gemm_wmma_direct_b_s4(const half* A, const half* B, half* C,
                                     int M, int N, int K) {
    constexpr int BM=128, BN=128, BK=32;
    constexpr int THREADS=16*16;
    constexpr int LD_A=40, LD_B=40;
    // Input tiles and output scratch are used in disjoint phases.
    // Both operands use 40-half row pitches; overlay input and output backing storage.
    struct InputStorage {
        half sA[4][BM][LD_A];
        half sB[4][BN][LD_B];
    };
    union SharedStorage {
        InputStorage input;
        float output[BM][BN];
    };
    static_assert(sizeof(InputStorage)==81920, "Unexpected input-storage padding");
    static_assert(sizeof(SharedStorage)==81920, "Unexpected shared-storage size");
    // Four padded input stages determine the 80 KiB union. Use dynamic
    // shared memory plus the host opt-in for allocations above 48 KiB.
    extern __shared__ __align__(32) unsigned char shared_bytes[];
    SharedStorage& storage=*reinterpret_cast<SharedStorage*>(shared_bytes);
    auto& sA=storage.input.sA;
    auto& sB=storage.input.sB;

    const int tid=threadIdx.y*blockDim.x+threadIdx.x;
    const int warp_id=tid/32;
    const int warp_m=warp_id/4;
    const int warp_n=warp_id%4;
    const int warp_row=warp_m*64;
    const int warp_col=warp_n*32;
    const int m_base=blockIdx.y*BM;
    const int n_base=blockIdx.x*BN;

    wmma::fragment<wmma::matrix_a,16,16,16,half,wmma::row_major> a_frag[4];
    wmma::fragment<wmma::matrix_b,16,16,16,half,wmma::col_major> b_frag[2];
    wmma::fragment<wmma::accumulator,16,16,16,float> c_frag[4][2];
    #pragma unroll
    for (int i=0;i<4;++i) {
        #pragma unroll
        for (int j=0;j<2;++j) wmma::fill_fragment(c_frag[i][j],0.0f);
    }

    const int tiles=(K+BK-1)/BK;
    // Start up to three groups; wait only for tile 0.
    for (int t=0;t<3 && t<tiles;++t) {
        prefetch_k32_direct_b_async(A,B,&sA[t][0][0],&sB[t][0][0],
                                     tid,m_base,n_base,t*BK,M,N,K);
        cp_async_commit_group();
    }
    if (tiles>=3) cp_async_wait_group2();
    else if (tiles==2) cp_async_wait_group1();
    else cp_async_wait_group0();
    __syncthreads();

    int read_buf=0;
    for (int k_base=0;k_base<K;k_base+=BK) {
        const int far_k=k_base+3*BK;
        const bool has_far=far_k<K;
        const bool has_next=k_base+BK<K;

        // Fourth slot: (read_buf+3)%4, released at the preceding boundary.
        // This slot was released at an earlier CTA boundary.
        if (has_far) {
            const int far_buf=(read_buf==0) ? 3 : read_buf-1;
            prefetch_k32_direct_b_async(A,B,&sA[far_buf][0][0],&sB[far_buf][0][0],
                               tid,m_base,n_base,far_k,M,N,K);
            cp_async_commit_group();
        }

        // One ready K32 stage supplies TWO K16 WMMA steps.
        // C accumulators stay live across both steps and all outer stages.
        #pragma unroll
        for (int mma_step=0;mma_step<BK/16;++mma_step) {
            const int frag_k=mma_step*16; // Local K start: 0, then 16.
            // Four A fragments and two B fragments support eight WMMA calls.
            // Reuse each A across both output-column tiles, and each B across
            // all four output-row tiles. All indices are uniform within a warp.
            #pragma unroll
            for (int i=0;i<4;++i)
                wmma::load_matrix_sync(a_frag[i],&sA[read_buf][warp_row+i*16][frag_k],LD_A);
            #pragma unroll
            for (int j=0;j<2;++j)
                wmma::load_matrix_sync(b_frag[j],&sB[read_buf][warp_col+j*16][frag_k],LD_B);
            #pragma unroll
            for (int i=0;i<4;++i) {
                #pragma unroll
                for (int j=0;j<2;++j)
                    wmma::mma_sync(c_frag[i][j],a_frag[i],b_frag[j],c_frag[i][j]);
            }
        }

        if (has_next) {
            // Retain exactly the newer groups; drain progressively at the tail.
            if (k_base+3*BK<K) cp_async_wait_group2();
            else if (k_base+2*BK<K) cp_async_wait_group1();
            else cp_async_wait_group0();
        }
        // Publish the next tile and release the current input slot for future reuse.
        __syncthreads();
        read_buf=(read_buf==3) ? 0 : read_buf+1;
    }

    // The final loop boundary has completed before this phase starts:
    // - all threads drained their cp.async groups;
    // - all warps finished reading the last A/B stage.
    // C accumulators are still held in registers, so input bytes can be reused.
    auto& sC=storage.output;
    #pragma unroll
    for (int i=0;i<4;++i) {
        #pragma unroll
        for (int j=0;j<2;++j)
            wmma::store_matrix_sync(&sC[warp_row+i*16][warp_col+j*16],
                                   c_frag[i][j],BN,wmma::mem_row_major);
    }
    __syncthreads();
    #pragma unroll
    for (int part=0;part<BM*BN/THREADS;++part) {
        const int index=tid+part*THREADS;
        const int row=index/BN;
        const int col=index%BN;
        const int gm=m_base+row;
        const int gn=n_base+col;
        if (gm<M && gn<N)
            C[static_cast<size_t>(gm)*N+gn]=__float2half_rn(sC[row][col]);
    }
}

// cuBLAS interprets the same row-major buffers as column-major matrices:
// A_col = A_row^T [K,M], B_col = B_row^T [K,N], C_col = C_row^T [N,M].
// Therefore C_col = B_row * A_row^T = op_T(B_col) * op_N(A_col).
static void run_cublas(cublasHandle_t handle,
                       const half* A, const half* B, half* C,
                       int M, int N, int K) {
    const float alpha = 1.0f;
    const float beta = 0.0f;
    BLAS_CHECK(cublasGemmEx(
        handle, CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        B, CUDA_R_16F, K,
        A, CUDA_R_16F, K,
        &beta,
        C, CUDA_R_16F, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
}

// Initial indexing test: values are exact multiples of 1/8 in [-0.5, 0.5].
// Products are multiples of 1/64; for K<=65536 every possible partial sum
// is exactly representable in FP32 and the final FP16 result stays finite.
static void fill_input(std::vector<half>& values, std::mt19937& rng) {
    std::uniform_int_distribution<int> dist(-4, 4);
    for (half& value : values) {
        value = __float2half_rn(static_cast<float>(dist(rng)) / 8.0f);
    }
}

// Exact numerical comparison is intentional for fill_input's test data.
// +0 and -0 compare equal. NaN/Inf always fail this finite-data test.
static bool check_result(const std::vector<half>& got,
                         const std::vector<half>& ref, int N) {
    size_t mismatches = 0;
    float max_abs_error = 0.0f;
    for (size_t i = 0; i < got.size(); ++i) {
        const float x = __half2float(got[i]);
        const float y = __half2float(ref[i]);
        const bool finite = std::isfinite(x) && std::isfinite(y);
        if (finite) max_abs_error = std::max(max_abs_error, std::fabs(x - y));
        if (!finite || x != y) {
            if (mismatches < 5) {
                std::printf("mismatch [%zu,%zu]: got=%g ref=%g\n",
                            i / static_cast<size_t>(N), i % N, x, y);
            }
            ++mismatches;
        }
    }
    std::printf("correctness: %s, mismatches=%zu/%zu, max_abs_error=%g\n",
                mismatches == 0 ? "PASS" : "FAIL",
                mismatches, got.size(), max_abs_error);
    return mismatches == 0;
}

// launch() enqueues computation into stream. Allocation, input generation,
// H2D/D2H copies and the correctness check are outside this interval.
template <class Launch>
static float benchmark_ms(Launch launch, cudaStream_t stream,
                           int warmup, int iters) {
    CUDA_CHECK(cudaStreamSynchronize(stream));
    usleep(100000);
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    for (int i = 0; i < warmup; ++i) launch();
    CUDA_CHECK(cudaStreamSynchronize(stream));

    CUDA_CHECK(cudaEventRecord(start, stream));
    for (int i = 0; i < iters; ++i) launch();
    CUDA_CHECK(cudaEventRecord(stop, stream));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float total_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&total_ms, start, stop));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    return total_ms / iters;
}


int main(int argc, char** argv) {
    if (argc != 1 && argc != 4 && argc != 5) {
        std::fprintf(stderr, "Usage: %s [M N K [iters]]\n", argv[0]);
        return EXIT_FAILURE;
    }
    const int M = argc >= 4 ? std::atoi(argv[1]) : 5376;
    const int N = argc >= 4 ? std::atoi(argv[2]) : 5376;
    const int K = argc >= 4 ? std::atoi(argv[3]) : 2048;
    const int iters = argc == 5 ? std::atoi(argv[4]) : 20;
    const int warmup = 3;
    if (M <= 0 || N <= 0 || K <= 0 || K > 65536 || iters <= 0) {
        std::fprintf(stderr,
                     "Require M,N,iters>0 and 1<=K<=65536 for the exact-input test.\n");
        return EXIT_FAILURE;
    }

    int device = 0, cublas_version = 0;
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    cublasHandle_t handle;
    BLAS_CHECK(cublasCreate(&handle));
    BLAS_CHECK(cublasSetStream(handle, stream));
    BLAS_CHECK(cublasSetPointerMode(handle, CUBLAS_POINTER_MODE_HOST));
    BLAS_CHECK(cublasSetMathMode(handle, static_cast<cublasMath_t>(
        CUBLAS_DEFAULT_MATH | CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION)));
    BLAS_CHECK(cublasGetVersion(handle, &cublas_version));

    std::printf("GPU=%s, SMs=%d, cuBLAS=%d\n",
                prop.name, prop.multiProcessorCount, cublas_version);
    std::printf("M=%d N=%d K=%d, warmup=%d iters=%d\n",
                M, N, K, warmup, iters);

    const size_t count_A = static_cast<size_t>(M) * K;
    const size_t count_B = static_cast<size_t>(N) * K;
    const size_t count_C = static_cast<size_t>(M) * N;
    const size_t bytes_A = count_A * sizeof(half);
    const size_t bytes_B = count_B * sizeof(half);
    const size_t bytes_C = count_C * sizeof(half);
    std::vector<half> h_A(count_A), h_B(count_B);
    std::vector<half> h_BT(count_B), h_got(count_C), h_ref(count_C);
    std::mt19937 rng(7);
    fill_input(h_A, rng);
    fill_input(h_B, rng);

    // Build an independent host reference in BT's row-major traversal order.
    std::vector<half> h_BT_ref;
    h_BT_ref.reserve(count_B);
    for (int k = 0; k < K; ++k) {
        for (int n = 0; n < N; ++n) {
            h_BT_ref.push_back(h_B[static_cast<size_t>(n) * K + k]);
        }
    }

    half *d_A, *d_B, *d_BT, *d_got, *d_ref;
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_A), bytes_A));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_B), bytes_B));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_BT), bytes_B));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_got), bytes_C));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_ref), bytes_C));
    CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), bytes_A, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), bytes_B, cudaMemcpyHostToDevice));






    constexpr int shared_bytes=75776, candidate_shared_bytes=81920;
    const dim3 block_base(16,16), block_candidate(16,16);
    const dim3 grid((N+127)/128,(M+127)/128);
    const dim3 fallback_block(16,16), fallback_grid((N+63)/64,(M+63)/64);
    const dim3 transpose_block(32,8);
    const dim3 transpose_grid((K+31)/32,(N+7)/8);
    const bool vector_layout=(K%8==0)&&(N%8==0);
    auto transpose=[&] {
        transpose_B<<<transpose_grid,transpose_block,0,stream>>>(d_B,d_BT,N,K);
        CUDA_CHECK(cudaGetLastError());
    };
    auto launch=[&](int version) {
        if (version==0 && !vector_layout) {
            gemm_wmma<<<fallback_grid,fallback_block,0,stream>>>(d_A,d_BT,d_got,M,N,K);
        } else if (version==0) {
            gemm_wmma_cta128_warp64x32_s4
                <<<grid,block_base,shared_bytes,stream>>>(d_A,d_BT,d_got,M,N,K);
        } else {
            gemm_wmma_direct_b_s4
                <<<grid,block_candidate,candidate_shared_bytes,stream>>>(d_A,d_B,d_got,M,N,K);
        }
        CUDA_CHECK(cudaGetLastError());
    };
    CUDA_CHECK(cudaFuncSetAttribute(gemm_wmma_cta128_warp64x32_s4,
                                   cudaFuncAttributeMaxDynamicSharedMemorySize,shared_bytes));
    CUDA_CHECK(cudaFuncSetAttribute(gemm_wmma_cta128_warp64x32_s4,
                                   cudaFuncAttributePreferredSharedMemoryCarveout,
                                   cudaSharedmemCarveoutMaxShared));
    CUDA_CHECK(cudaFuncSetAttribute(gemm_wmma_direct_b_s4,
                                   cudaFuncAttributeMaxDynamicSharedMemorySize,candidate_shared_bytes));
    // Direct B: two blocks need 2*(80+1)=162 KiB on the measured SM80 device.
    // Request enough shared capacity; this preference is verified by ncu.
    CUDA_CHECK(cudaFuncSetAttribute(gemm_wmma_direct_b_s4,
                                   cudaFuncAttributePreferredSharedMemoryCarveout,
                                   cudaSharedmemCarveoutMaxShared));
    cudaFuncAttributes base_attr{},candidate_attr{};
    CUDA_CHECK(cudaFuncGetAttributes(&base_attr,gemm_wmma_cta128_warp64x32_s4));
    CUDA_CHECK(cudaFuncGetAttributes(&candidate_attr,gemm_wmma_direct_b_s4));
    std::printf("compiled step18_s4: REG=%d, LOCAL=%zu, STATIC_SHARED=%zu, DYNAMIC_SHARED=%d bytes\n",
                base_attr.numRegs,base_attr.localSizeBytes,base_attr.sharedSizeBytes,shared_bytes);
    std::printf("compiled step19_directB: REG=%d, LOCAL=%zu, STATIC_SHARED=%zu, DYNAMIC_SHARED=%d bytes\n",
                candidate_attr.numRegs,candidate_attr.localSizeBytes,candidate_attr.sharedSizeBytes,candidate_shared_bytes);
    int base_blocks=0,candidate_blocks=0;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &base_blocks,gemm_wmma_cta128_warp64x32_s4,256,shared_bytes));
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &candidate_blocks,gemm_wmma_direct_b_s4,256,candidate_shared_bytes));
    std::printf("Occupancy API: step18_s4=%d CTA/SM, step19_directB=%d CTA/SM (resource limits)\n",
                base_blocks,candidate_blocks);
    std::printf("Both CTA128x128/K32/.cg/warp64x32/256 threads/four buffers\n");
    std::printf("step18_s4: packed BT, 74KiB; step19_directB: original B, 80KiB shared per CTA\n");
    std::printf("Baseline 16B path: %s; directB uses scalar edge copies when K is unaligned\n",
                vector_layout ? "enabled" : "scalar WMMA fallback");
    auto blas=[&] {run_cublas(handle,d_A,d_B,d_ref,M,N,K);};
    const char* names[]={"step18_s4","step19_directB"};

    CUDA_CHECK(cudaMemsetAsync(d_BT,0xff,bytes_B,stream));
    transpose();
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaMemcpy(h_BT.data(),d_BT,bytes_B,cudaMemcpyDeviceToHost));
    std::printf("BT layout vs host reference:\n");
    bool correct=check_result(h_BT,h_BT_ref,N);
    if (correct) {
        blas();
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaMemcpy(h_ref.data(),d_ref,bytes_C,cudaMemcpyDeviceToHost));
        for (int version=0;version<2;++version) {
            CUDA_CHECK(cudaMemsetAsync(d_got,0xff,bytes_C,stream));
            launch(version);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            CUDA_CHECK(cudaMemcpy(h_got.data(),d_got,bytes_C,cudaMemcpyDeviceToHost));
            std::printf("%s vs cuBLAS:\n",names[version]);
            const bool passed=check_result(h_got,h_ref,N);
            correct=passed&&correct;
        }
    }
    if (correct) {
        const float ms_base=benchmark_ms([&]{launch(0);},stream,warmup,iters);
        const float ms_candidate=benchmark_ms([&]{launch(1);},stream,warmup,iters);
        const float blas_ms=benchmark_ms(blas,stream,warmup,iters);
        const float transpose_ms=benchmark_ms(transpose,stream,warmup,iters);
        const float pair_base=benchmark_ms([&]{transpose();launch(0);},stream,warmup,iters);
        const double flops=2.0*M*N*K;
        auto tflops=[&](double ms){return flops/(ms*1.0e9);};
        std::printf("work: %.3f GFLOP per GEMM\n",flops/1.0e9);
        std::printf("All table rows start with original row-major A[M,K] and B[N,K].\n");
        std::printf("%-20s %12s %12s\n","implementation","ms/GEMM","TFLOP/s");
        std::printf("%-20s %12.6f %12.3f\n","step18_s4+transpose",pair_base,tflops(pair_base));
        std::printf("%-20s %12.6f %12.3f\n","step19_directB",ms_candidate,tflops(ms_candidate));
        std::printf("%-20s %12.6f %12.3f\n","cuBLAS",blas_ms,tflops(blas_ms));
        std::printf("step18_s4 GEMM-only: %.6f ms, %.3f TFLOP/s\n",ms_base,tflops(ms_base));
        std::printf("transpose_B GPU time: %.6f ms\n",transpose_ms);
        std::printf("GEMM-only step18_s4 / directB = %.3f\n",ms_base/ms_candidate);
        std::printf("Original-B path speedup = %.3f; directB / cuBLAS throughput = %.2f%%\n",
                    pair_base/ms_candidate,100.0*blas_ms/ms_candidate);
    } else {
        std::printf("Timing skipped because a correctness check failed.\n");
    }

    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_BT));
    CUDA_CHECK(cudaFree(d_got));
    CUDA_CHECK(cudaFree(d_ref));
    BLAS_CHECK(cublasDestroy(handle));
    CUDA_CHECK(cudaStreamDestroy(stream));
    return correct ? EXIT_SUCCESS : EXIT_FAILURE;
}