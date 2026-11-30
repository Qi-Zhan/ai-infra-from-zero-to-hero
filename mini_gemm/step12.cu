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

// Step 10 input helper: issue one K16 tile into the selected shared slices.
// This helper issues copies/zero-fills only. Its caller commits and waits.
// Loading: warps 0..3 fill A; warps 4..7 fill BT, one 16B vector per thread.
__device__ __forceinline__ void prefetch_k16_async(
    const half* A, const half* BT, half* stage_A, half* stage_BT,
    int tid, int m_base, int n_base, int k_base, int M, int N, int K) {
    constexpr int BM=64, BN=64, BK=16, VEC=8;
    constexpr int LD_A=24, LD_BT=72;
    constexpr int A_VECTORS=BM*BK/VEC;
    const half zero=__float2half_rn(0.0f);
    if (tid<A_VECTORS) {
        const int vector_id=tid;
        const int row=vector_id/(BK/VEC);
        const int col=(vector_id%(BK/VEC))*VEC;
        const int gm=m_base+row;
        const int gk=k_base+col;
        half* dst=stage_A+row*LD_A+col;
        if (gm<M && gk+VEC<=K) {
            copy16_async(dst,A+static_cast<size_t>(gm)*K+gk);
        } else {
            #pragma unroll
            for (int i=0;i<VEC;++i) dst[i]=zero;
        }
    } else {
        const int vector_id=tid-A_VECTORS;
        const int row=vector_id/(BN/VEC);
        const int col=(vector_id%(BN/VEC))*VEC;
        const int gk=k_base+row;
        const int gn=n_base+col;
        half* dst=stage_BT+row*LD_BT+col;
        if (gk<K && gn+VEC<=N) {
            copy16_async(dst,BT+static_cast<size_t>(gk)*N+gn);
        } else {
            #pragma unroll
            for (int i=0;i<VEC;++i) dst[i]=zero;
        }
    }
}

// Step 11: three input buffers, two-tile lookahead, complete implementation.
// CTA64x64, block(16,16), K16. Each thread issues at most one copy per tile.
// Before computing t: tile t is ready, t+1 is prefetched, then t+2 is issued.
// After compute: wait for t+1 while allowing t+2 to remain pending.
__global__ void gemm_wmma_cpasync_tb(const half* A, const half* BT, half* C,
                                     int M, int N, int K) {
    constexpr int BM=64, BN=64, BK=16;
    constexpr int THREADS=16*16;
    constexpr int LD_A=24, LD_BT=72;
    __shared__ __align__(32) half sA[3][BM][LD_A];
    __shared__ __align__(32) half sBT[3][BK][LD_BT];
    __shared__ __align__(32) float sC[BM][BN];

    const int tid=threadIdx.y*blockDim.x+threadIdx.x;
    const int warp_id=tid/32;
    const int warp_m=warp_id/4;
    const int warp_n=warp_id%4;
    const int warp_row=warp_m*32;
    const int warp_col=warp_n*16;
    const int m_base=blockIdx.y*BM;
    const int n_base=blockIdx.x*BN;

    wmma::fragment<wmma::matrix_a,16,16,16,half,wmma::row_major> a_top,a_bottom;
    wmma::fragment<wmma::matrix_b,16,16,16,half,wmma::row_major> b_frag;
    wmma::fragment<wmma::accumulator,16,16,16,float> c_top,c_bottom;
    wmma::fill_fragment(c_top,0.0f);
    wmma::fill_fragment(c_bottom,0.0f);

    // Prologue: issue tile 0 and, when present, tile 1 before waiting for tile 0.
    prefetch_k16_async(A,BT,&sA[0][0][0],&sBT[0][0][0],
                       tid,m_base,n_base,0,M,N,K);
    cp_async_commit_group();
    if (BK<K) {
        prefetch_k16_async(A,BT,&sA[1][0][0],&sBT[1][0][0],
                           tid,m_base,n_base,BK,M,N,K);
        cp_async_commit_group();
        cp_async_wait_group1(); // Tile 0 is ready; tile 1 may still be pending.
    } else {
        cp_async_wait_group0(); // A single K tile has no newer group to retain.
    }
    __syncthreads();

    int read_buf=0;
    for (int k_base=0;k_base<K;k_base+=BK) {
        const int far_k=k_base+2*BK;
        const bool has_far=far_k<K;
        const bool has_next=k_base+BK<K;

        // (read_buf+2)%3, expressed as a small ring update without division.
        // This slot was released at an earlier CTA boundary.
        if (has_far) {
            const int far_buf=(read_buf==0) ? 2 : read_buf-1;
            prefetch_k16_async(A,BT,&sA[far_buf][0][0],&sBT[far_buf][0][0],
                               tid,m_base,n_base,far_k,M,N,K);
            cp_async_commit_group();
        }

        // Consume only the already-ready current tile.
        wmma::load_matrix_sync(a_top,&sA[read_buf][warp_row][0],LD_A);
        wmma::load_matrix_sync(a_bottom,&sA[read_buf][warp_row+16][0],LD_A);
        wmma::load_matrix_sync(b_frag,&sBT[read_buf][0][warp_col],LD_BT);
        wmma::mma_sync(c_top,a_top,b_frag,c_top);
        wmma::mma_sync(c_bottom,a_bottom,b_frag,c_bottom);

        if (has_next) {
            if (has_far) {
                // Next tile t+1 completes; the latest group t+2 may stay in flight.
                cp_async_wait_group1();
            } else {
                // Drain: only t+1 remains, so wait for that final group as well.
                cp_async_wait_group0();
            }
        }
        // Publish the next tile and release the current input slot for future reuse.
        __syncthreads();
        read_buf=(read_buf==2) ? 0 : read_buf+1;
    }

    wmma::store_matrix_sync(&sC[warp_row][warp_col],c_top,BN,wmma::mem_row_major);
    wmma::store_matrix_sync(&sC[warp_row+16][warp_col],c_bottom,BN,wmma::mem_row_major);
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


// Step 12 exercise: a K32 stage has 256 A vectors and 256 BT vectors.
// Every thread issues one 16B A copy AND one 16B BT copy, then the caller
// commits both copies as one group. Both row pitches are in half elements.
__device__ __forceinline__ void prefetch_k32_async(
    const half* A, const half* BT, half* stage_A, half* stage_BT,
    int tid, int m_base, int n_base, int k_base, int M, int N, int K) {
    constexpr int BM=64, BN=64, BK=32, VEC=8;
    constexpr int LD_A=40, LD_BT=72;
    const half zero=__float2half_rn(0.0f);

    const int a_row= tid / 4; // tid is an A-vector id; four vectors per row.
    const int a_col= (tid % 4) * 8; // Starting half-column, not a byte offset.
    const int gm=m_base+a_row;
    const int gka=k_base+a_col;
    half* dst_A=stage_A+a_row*LD_A+a_col;
    if (gm<M && gka+VEC<=K) {
        copy16_async(dst_A,A+static_cast<size_t>(gm)*K+gka);
    } else {
        #pragma unroll
        for (int i=0;i<VEC;++i) dst_A[i]=zero;
    }

    const int b_row=tid / 8; // tid is also a BT-vector id; eight per row.
    const int b_col=tid % 8 * 8;
    const int gkb=k_base+b_row;
    const int gn=n_base+b_col;
    half* dst_BT=stage_BT+b_row*LD_BT+b_col;
    if (gkb<K && gn+VEC<=N) {
        copy16_async(dst_BT,BT+static_cast<size_t>(gkb)*N+gn);
    } else {
        #pragma unroll
        for (int i=0;i<VEC;++i) dst_BT[i]=zero;
    }
}

// Step 12 candidate: same CTA64x64, eight 32x16 warps, three buffers,
// and .cg policy; K stage changes from 16 to 32. Input storage is
// A[3][64][40] + BT[3][32][72]; FP32 C[64][64] stays separate.
// Shared demand: 3*(64*40*2 + 32*72*2) + 64*64*4 = 45568 bytes.
__global__ void gemm_wmma_cpasync_tb_k32(const half* A, const half* BT, half* C,
                                     int M, int N, int K) {
    constexpr int BM=64, BN=64, BK=32;
    constexpr int THREADS=16*16;
    constexpr int LD_A=40, LD_BT=72;
    __shared__ __align__(32) half sA[3][BM][LD_A];
    __shared__ __align__(32) half sBT[3][BK][LD_BT];
    __shared__ __align__(32) float sC[BM][BN];

    const int tid=threadIdx.y*blockDim.x+threadIdx.x;
    const int warp_id=tid/32;
    const int warp_m=warp_id/4;
    const int warp_n=warp_id%4;
    const int warp_row=warp_m*32;
    const int warp_col=warp_n*16;
    const int m_base=blockIdx.y*BM;
    const int n_base=blockIdx.x*BN;

    wmma::fragment<wmma::matrix_a,16,16,16,half,wmma::row_major> a_top,a_bottom;
    wmma::fragment<wmma::matrix_b,16,16,16,half,wmma::row_major> b_frag;
    wmma::fragment<wmma::accumulator,16,16,16,float> c_top,c_bottom;
    wmma::fill_fragment(c_top,0.0f);
    wmma::fill_fragment(c_bottom,0.0f);

    // Prologue: issue tile 0 and, when present, tile 1 before waiting for tile 0.
    prefetch_k32_async(A,BT,&sA[0][0][0],&sBT[0][0][0],
                       tid,m_base,n_base,0,M,N,K);
    cp_async_commit_group();
    if (BK<K) {
        prefetch_k32_async(A,BT,&sA[1][0][0],&sBT[1][0][0],
                           tid,m_base,n_base,BK,M,N,K);
        cp_async_commit_group();
        cp_async_wait_group1(); // Tile 0 is ready; tile 1 may still be pending.
    } else {
        cp_async_wait_group0(); // A single K tile has no newer group to retain.
    }
    __syncthreads();

    int read_buf=0;
    for (int k_base=0;k_base<K;k_base+=BK) {
        const int far_k=k_base+2*BK;
        const bool has_far=far_k<K;
        const bool has_next=k_base+BK<K;

        // (read_buf+2)%3, expressed as a small ring update without division.
        // This slot was released at an earlier CTA boundary.
        if (has_far) {
            const int far_buf=(read_buf==0) ? 2 : read_buf-1;
            prefetch_k32_async(A,BT,&sA[far_buf][0][0],&sBT[far_buf][0][0],
                               tid,m_base,n_base,far_k,M,N,K);
            cp_async_commit_group();
        }

        // One ready K32 stage supplies TWO K16 WMMA steps.
        // C accumulators stay live across both steps and all outer stages.
        #pragma unroll
        for (int mma_step=0;mma_step<BK/16;++mma_step) {
            const int frag_k=mma_step * 16; // Local K start: 0, then 16.
            wmma::load_matrix_sync(a_top,&sA[read_buf][warp_row][frag_k],LD_A);
            wmma::load_matrix_sync(a_bottom,&sA[read_buf][warp_row+16][frag_k],LD_A);
            wmma::load_matrix_sync(b_frag,&sBT[read_buf][frag_k][warp_col],LD_BT);
            wmma::mma_sync(c_top,a_top,b_frag,c_top);
            wmma::mma_sync(c_bottom,a_bottom,b_frag,c_bottom);
        }

        if (has_next) {
            if (has_far) {
                // Next tile t+1 completes; the latest group t+2 may stay in flight.
                cp_async_wait_group1();
            } else {
                // Drain: only t+1 remains, so wait for that final group as well.
                cp_async_wait_group0();
            }
        }
        // Publish the next tile and release the current input slot for future reuse.
        __syncthreads();
        read_buf=(read_buf==2) ? 0 : read_buf+1;
    }

    wmma::store_matrix_sync(&sC[warp_row][warp_col],c_top,BN,wmma::mem_row_major);
    wmma::store_matrix_sync(&sC[warp_row+16][warp_col],c_bottom,BN,wmma::mem_row_major);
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






    const dim3 block_base(16, 16);
    const dim3 block_candidate(16, 16);
    const dim3 grid_base((N + 63) / 64, (M + 63) / 64);
    const dim3 grid_candidate((N + 63) / 64, (M + 63) / 64);
    const dim3 transpose_block(32, 8);
    const dim3 transpose_grid((K + transpose_block.x - 1) / transpose_block.x,
                              (N + transpose_block.y - 1) / transpose_block.y);
    auto transpose = [&] {
        transpose_B<<<transpose_grid, transpose_block, 0, stream>>>(d_B, d_BT, N, K);
        CUDA_CHECK(cudaGetLastError());
    };
    const bool vector_layout = (K % 8 == 0) && (N % 8 == 0);
    auto baseline = [&] {
        if (vector_layout) {
            gemm_wmma_cpasync_tb<<<grid_base, block_base, 0, stream>>>(d_A, d_BT, d_got, M, N, K);
        } else {
            gemm_wmma<<<grid_base, block_base, 0, stream>>>(d_A, d_BT, d_got, M, N, K);
        }
        CUDA_CHECK(cudaGetLastError());
    };
    auto candidate = [&] {
        if (!vector_layout) {
            baseline();
            return;
        }
        gemm_wmma_cpasync_tb_k32<<<grid_candidate, block_candidate, 0, stream>>>(d_A, d_BT, d_got, M, N, K);
        CUDA_CHECK(cudaGetLastError());
    };
    // Compiler resources are queried outside correctness and timing intervals.
    cudaFuncAttributes k16_attr{}, k32_attr{};
    CUDA_CHECK(cudaFuncGetAttributes(&k16_attr, gemm_wmma_cpasync_tb));
    CUDA_CHECK(cudaFuncGetAttributes(&k32_attr, gemm_wmma_cpasync_tb_k32));
    std::printf("compiled K16: REG=%d, SHARED=%zu bytes\n", k16_attr.numRegs, k16_attr.sharedSizeBytes);
    std::printf("compiled K32: REG=%d, SHARED=%zu bytes\n", k32_attr.numRegs, k32_attr.sharedSizeBytes);
    auto blas = [&] { run_cublas(handle, d_A, d_B, d_ref, M, N, K); };
    auto prepare_then_candidate = [&] { transpose(); candidate(); };
    std::printf("CTA=64x64, K stages=16 vs 32, block=16x16, FP16 output\n");
    std::printf("K16 TB baseline: grid=(%u,%u), block=(%u,%u), shared=32512 bytes\n",
                grid_base.x, grid_base.y, block_base.x, block_base.y);
    std::printf("K32 TB candidate: grid=(%u,%u), block=(%u,%u), shared=45568 bytes\n",
                grid_candidate.x, grid_candidate.y, block_candidate.x, block_candidate.y);

    std::printf("Aligned 16B input-copy path: %s\n",
                vector_layout ? "enabled" : "fallback to scalar-copy WMMA (N/K not multiples of 8)");

    CUDA_CHECK(cudaMemsetAsync(d_BT, 0xff, bytes_B, stream));
    transpose();
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaMemcpy(h_BT.data(), d_BT, bytes_B, cudaMemcpyDeviceToHost));
    std::printf("BT layout vs host reference [K,N]:\n");
    bool correct = check_result(h_BT, h_BT_ref, N);
    if (correct) {
        blas();
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaMemcpy(h_ref.data(), d_ref, bytes_C, cudaMemcpyDeviceToHost));

        CUDA_CHECK(cudaMemsetAsync(d_got, 0xff, bytes_C, stream));
        baseline();
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaMemcpy(h_got.data(), d_got, bytes_C, cudaMemcpyDeviceToHost));
        std::printf("gemm_wmma_cpasync_tb vs cuBLAS:\n");
        const bool baseline_correct = check_result(h_got, h_ref, N);

        CUDA_CHECK(cudaMemsetAsync(d_got, 0xff, bytes_C, stream));
        candidate();
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaMemcpy(h_got.data(), d_got, bytes_C, cudaMemcpyDeviceToHost));
        std::printf("gemm_wmma_cpasync_tb_k32 vs cuBLAS:\n");
        const bool candidate_correct = check_result(h_got, h_ref, N);
        correct = baseline_correct && candidate_correct;
    }

    if (correct) {
        const float baseline_ms = benchmark_ms(baseline, stream, warmup, iters);
        const float candidate_ms = benchmark_ms(candidate, stream, warmup, iters);
        const float blas_ms = benchmark_ms(blas, stream, warmup, iters);
        const float transpose_ms = benchmark_ms(transpose, stream, warmup, iters);
        const float pair_ms = benchmark_ms(prepare_then_candidate, stream, warmup, iters);
        const double flops = 2.0 * M * N * K;
        auto tflops = [&](double ms) { return flops / (ms * 1.0e9); };
        std::printf("work: %.3f GFLOP per GEMM\n", flops / 1.0e9);
        std::printf("%-28s %12s %12s\n", "implementation", "ms/GEMM", "TFLOP/s");
        std::printf("%-28s %12.6f %12.3f\n", "gemm_wmma_cpasync_tb", baseline_ms, tflops(baseline_ms));
        std::printf("%-28s %12.6f %12.3f\n", "gemm_wmma_cpasync_tb_k32", candidate_ms, tflops(candidate_ms));
        std::printf("%-28s %12.6f %12.3f\n", "cuBLAS", blas_ms, tflops(blas_ms));
        std::printf("transpose_B GPU time: %.6f ms\n", transpose_ms);
        std::printf("transpose_B + gemm_wmma_cpasync_tb_k32 GPU interval: %.6f ms\n", pair_ms);
        std::printf("gemm_wmma_cpasync_tb_ms / gemm_wmma_cpasync_tb_k32_ms = %.3f\n", baseline_ms / candidate_ms);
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