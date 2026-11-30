// Step29: compile-time four-slot rotation, derived from step25.
// Same CTA128x128, warp64x32, K32, four shared stages, 256 threads, 64KiB.
// Fast path: M,N,K are multiples of 128. Other shapes use the step25 kernel.
// Full-tile copies have no per-vector bounds branch; shared XOR is unchanged.
// Roll the outer K128 loop, unroll its four slots and each slot's two K16 steps.
// The copy/commit/wait/barrier order matches step25; no extra fragment buffering.
// Set GEMM_ABBA=1 to print three additional interleaved timing groups.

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

// Shared-layout helpers: coordinates are in half elements, not bytes.
// A shared row has 32 half = four 16B groups. Preserve order inside each group.
// mask sequence for rows 0..7: 0,0,1,1,2,2,3,3; repeat every eight rows.
__device__ __forceinline__ int swizzle_col(int row,int col) {
    const int group=col/8;
    const int within=col%8;
    const int mask=(row % 8) / 2;
    const int physical_group=group ^ mask;
    return physical_group*8+within;
}

// Same 256-thread ownership as step19: two vector ids per thread and operand.
// Only shared destination addresses change; original global A/B rows are retained.
__device__ __forceinline__ void prefetch_k32_swizzle_async(
    const half* A,const half* B,half* stage_A,half* stage_B,
    int tid,int m_base,int n_base,int k_base,int M,int N,int K) {
    constexpr int VEC=8,LD=32,THREADS=256;
    const half zero=__float2half_rn(0.0f);
    #pragma unroll
    for (int part=0;part<2;++part) {
        const int vector_id=tid+part*THREADS;
        const int row= vector_id / 4;
        const int col= (vector_id % 4) * 8;
        const int physical_col=swizzle_col(row,col);
        const int gm=m_base+row, gn=n_base+row, gk=k_base+col;
        half* dst_A=stage_A+row*LD+physical_col;
        half* dst_B=stage_B+row*LD+physical_col;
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

// ldmatrix.x4 receives 32 ROW addresses, one per lane:
// lanes  0.. 7 -> matrix 0: logical rows 0..7,   k 0..7
// lanes  8..15 -> matrix 1: logical rows 8..15,  k 0..7
// lanes 16..23 -> matrix 2: logical rows 0..7,   k 8..15
// lanes 24..31 -> matrix 3: logical rows 8..15,  k 8..15
// tile_row/tile_k are the logical origin of this 16x16 tile in the K32 stage.
// All 32 lanes execute the instruction. Each receives FOUR packed-half registers.
__device__ __forceinline__ void load16x16_swizzled(
    unsigned (&frag)[4],const half* stage,int tile_row,int tile_k,int lane) {
    const int row=tile_row + lane % 16;
    const int col=tile_k + (lane / 16) * 8;
    const half* ptr=stage+row*32+swizzle_col(row,col);
    const unsigned address=static_cast<unsigned>(__cvta_generic_to_shared(ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
        : "=r"(frag[0]),"=r"(frag[1]),"=r"(frag[2]),"=r"(frag[3])
        : "r"(address) : "memory");
}

// One warp computes 16x8x16. Register layout follows the PTX ISA.
// A: four packed f16x2 registers. B: two packed f16x2. C/D: four float registers.
__device__ __forceinline__ void mma_m16n8k16(
    float (&d)[4],const unsigned (&a)[4],unsigned b0,unsigned b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3])
        : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b0),"r"(b1));
}

// Step22 B loader: x4 matrix order is P,Q,R,S (row-major quadrant order).
// lanes  0.. 7: n0..7,   k0..7   -> register 0
// lanes  8..15: n0..7,   k8..15  -> register 1
// lanes 16..23: n8..15,  k0..7   -> register 2
// lanes 24..31: n8..15,  k8..15  -> register 3
// Each N8 MMA receives adjacent register pairs (0,1) or (2,3).
__device__ __forceinline__ void load16x16_bpaired_swizzled(
    unsigned (&frag)[4],const half* stage,int tile_row,int tile_k,int lane) {
    const int row=tile_row + (lane/16)*8 + lane%8;         // N8 group changes at lane 16
    const int col=tile_k + ((lane/8)%2)*8;         // K8 half changes at lane 8
    const half* ptr=stage+row*32+swizzle_col(row,col);
    const unsigned address=static_cast<unsigned>(__cvta_generic_to_shared(ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
        : "=r"(frag[0]),"=r"(frag[1]),"=r"(frag[2]),"=r"(frag[3])
        : "r"(address) : "memory");
}

// Step22 candidate.
// Step22 measured control.
__device__ __forceinline__ void prefetch_fast(
    const half* A,const half* B,half* stage_A,half* stage_B,
    int tid,int m_base,int n_base,int k_base,int M,int N,int K) {
    #pragma unroll
    for(int part=0;part<2;++part) {
        const int row=(tid+part*256)/4;
        const int col=(tid%4)*8;
        const int physical=col ^ (((row>>1)&3)<<3);
        copy16_async(stage_A+row*32+physical,A+static_cast<size_t>(m_base+row)*K+k_base+col);
        copy16_async(stage_B+row*32+physical,B+static_cast<size_t>(n_base+row)*K+k_base+col);
    }
}
__device__ __forceinline__ int swizzle_fast(int row,int col) { return col ^ (((row>>1)&3)<<3); }
__device__ __forceinline__ void load_a_fast(
    unsigned (&frag)[4],const half* stage,int tile_row,int tile_k,int lane) {
    const int row=tile_row + lane % 16;
    const int col=tile_k + (lane / 16) * 8;
    const half* ptr=stage+row*32+swizzle_fast(row,col);
    const unsigned address=static_cast<unsigned>(__cvta_generic_to_shared(ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
        : "=r"(frag[0]),"=r"(frag[1]),"=r"(frag[2]),"=r"(frag[3])
        : "r"(address) : "memory");
}

__device__ __forceinline__ void load_b_fast(
    unsigned (&frag)[4],const half* stage,int tile_row,int tile_k,int lane) {
    const int row=tile_row + (lane/16)*8 + lane%8;         // N8 group changes at lane 16
    const int col=tile_k + ((lane/8)%2)*8;         // K8 half changes at lane 8
    const half* ptr=stage+row*32+swizzle_fast(row,col);
    const unsigned address=static_cast<unsigned>(__cvta_generic_to_shared(ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
        : "=r"(frag[0]),"=r"(frag[1]),"=r"(frag[2]),"=r"(frag[3])
        : "r"(address) : "memory");
}

__global__ __launch_bounds__(256,2) void gemm_mma_swizzle_midprefetch_s4(const half* A, const half* B, half* C,
                                     int M, int N, int K) {
    constexpr int BM=128, BN=128, BK=32;
    constexpr int THREADS=16*16;
    constexpr int LD_A=32, LD_B=32;
    // Input tiles and output scratch are used in disjoint phases.
    // Both operands use 32-half row pitches; overlay input and output backing storage.
    struct InputStorage {
        half sA[4][BM][LD_A];
        half sB[4][BN][LD_B];
    };
    union SharedStorage {
        InputStorage input;
        float output[BM][BN];
    };
    static_assert(sizeof(InputStorage)==65536, "Unexpected input-storage padding");
    static_assert(sizeof(SharedStorage)==65536, "Unexpected shared-storage size");
    // Four compact input stages determine the 64 KiB union. Use dynamic
    // shared memory plus the host opt-in for allocations above 48 KiB.
    extern __shared__ __align__(128) unsigned char swizzle_shared_bytes[];
    SharedStorage& storage=*reinterpret_cast<SharedStorage*>(swizzle_shared_bytes);
    auto& sA=storage.input.sA;
    auto& sB=storage.input.sB;

    const int tid=threadIdx.y*blockDim.x+threadIdx.x;
    const int warp_id=tid/32;
    const int lane=tid%32;
    const int warp_m=warp_id/4;
    const int warp_n=warp_id%4;
    const int warp_row=warp_m*64;
    const int warp_col=warp_n*32;
    const int m_base=blockIdx.y*BM;
    const int n_base=blockIdx.x*BN;

    unsigned a_frag[4][4],b_frag[2][4];
    float c_frag[4][4][4];
    #pragma unroll
    for (int i=0;i<4;++i) {
        #pragma unroll
        for (int j=0;j<4;++j) {
            #pragma unroll
            for (int v=0;v<4;++v) c_frag[i][j][v]=0.0f;
        }
    }

    const int tiles=(K+BK-1)/BK;
    // Start up to three groups; wait only for tile 0.
    for (int t=0;t<3 && t<tiles;++t) {
        prefetch_k32_swizzle_async(A,B,&sA[t][0][0],&sB[t][0][0],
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

        // One ready K32 stage supplies TWO K16 MMA steps.
        // C accumulators stay live across both steps and all outer stages.
        #pragma unroll
        for (int mma_step=0;mma_step<BK/16;++mma_step) {
            const int frag_k=mma_step*16; // Local K start: 0, then 16.
            #pragma unroll
            for (int i=0;i<4;++i)
                load16x16_swizzled(a_frag[i],&sA[read_buf][0][0],
                                  warp_row+i*16,frag_k,lane);
            #pragma unroll
            for (int j=0;j<2;++j)
                load16x16_bpaired_swizzled(b_frag[j],&sB[read_buf][0][0],
                                  warp_col+j*16,frag_k,lane);
            // B's x4 fragments are now ordered P,Q,R,S.
            // The first N8 uses registers (0,1); the second uses (2,3).
            // A, shared swizzle, MMA count and accumulator coordinates are retained.
            #pragma unroll
            for (int i=0;i<4;++i) {
                #pragma unroll
                for (int j=0;j<4;++j)
                    mma_m16n8k16(c_frag[i][j],a_frag[i],
                                 b_frag[j/2][(j%2)*2],b_frag[j/2][(j%2)*2+1]);
            }

            // Same far tile and group as step22, now after the first K16 compute.
            // The loop is unrolled: mma_step==0 does not add a runtime branch.
            // far_buf is a free slot, distinct from the current read_buf.
            if (mma_step==0 && has_far) {
                const int far_buf=(read_buf==0) ? 3 : read_buf-1;
                prefetch_k32_swizzle_async(A,B,&sA[far_buf][0][0],&sB[far_buf][0][0],
                                   tid,m_base,n_base,far_k,M,N,K);
                cp_async_commit_group();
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
    // Explicit PTX accumulator mapping, materialized into the same C scratch.
    // Each lane owns two adjacent columns in each of two rows, eight apart.
    #pragma unroll
    for (int i=0;i<4;++i) {
        #pragma unroll
        for (int j=0;j<4;++j) {
            const int row=warp_row+i*16+lane/4;
            const int col=warp_col+j*8+(lane%4)*2;
            *reinterpret_cast<float2*>(&sC[row][col])=
                make_float2(c_frag[i][j][0],c_frag[i][j][1]);
            *reinterpret_cast<float2*>(&sC[row+8][col])=
                make_float2(c_frag[i][j][2],c_frag[i][j][3]);
        }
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

__global__ __launch_bounds__(256,2) void gemm_mma_swizzle_static4_s4(const half* A, const half* B, half* C,
                                     int M, int N, int K) {
    constexpr int BM=128, BN=128, BK=32;
    constexpr int THREADS=16*16;
    constexpr int LD_A=32, LD_B=32;
    // Input tiles and output scratch are used in disjoint phases.
    // Both operands use 32-half row pitches; overlay input and output backing storage.
    struct InputStorage {
        half sA[4][BM][LD_A];
        half sB[4][BN][LD_B];
    };
    union SharedStorage {
        InputStorage input;
        float output[BM][BN];
    };
    static_assert(sizeof(InputStorage)==65536, "Unexpected input-storage padding");
    static_assert(sizeof(SharedStorage)==65536, "Unexpected shared-storage size");
    // Four compact input stages determine the 64 KiB union. Use dynamic
    // shared memory plus the host opt-in for allocations above 48 KiB.
    extern __shared__ __align__(128) unsigned char swizzle_shared_bytes[];
    SharedStorage& storage=*reinterpret_cast<SharedStorage*>(swizzle_shared_bytes);
    auto& sA=storage.input.sA;
    auto& sB=storage.input.sB;

    const int tid=threadIdx.y*blockDim.x+threadIdx.x;
    const int warp_id=tid/32;
    const int lane=tid%32;
    const int warp_m=warp_id/4;
    const int warp_n=warp_id%4;
    const int warp_row=warp_m*64;
    const int warp_col=warp_n*32;
    const int m_base=blockIdx.y*BM;
    const int n_base=blockIdx.x*BN;

    unsigned a_frag[4][4],b_frag[2][4];
    float c_frag[4][4][4];
    #pragma unroll
    for (int i=0;i<4;++i) {
        #pragma unroll
        for (int j=0;j<4;++j) {
            #pragma unroll
            for (int v=0;v<4;++v) c_frag[i][j][v]=0.0f;
        }
    }

    const int tiles=(K+BK-1)/BK;
    // Start up to three groups; wait only for tile 0.
    for (int t=0;t<3 && t<tiles;++t) {
        prefetch_fast(A,B,&sA[t][0][0],&sB[t][0][0],
                                     tid,m_base,n_base,t*BK,M,N,K);
        cp_async_commit_group();
    }
    if (tiles>=3) cp_async_wait_group2();
    else if (tiles==2) cp_async_wait_group1();
    else cp_async_wait_group0();
    __syncthreads();

    for (int k_outer=0;k_outer<K;k_outer+=4*BK) {
        #pragma unroll
        for (int read_buf=0;read_buf<4;++read_buf) {
            const int k_base=k_outer+read_buf*BK;
            const int far_k=k_base+3*BK;
            const bool has_far=far_k<K;
            const bool has_next=k_base+BK<K;

            // One ready K32 stage supplies TWO K16 MMA steps.
            // C accumulators stay live across both steps and all outer stages.
            #pragma unroll
            for (int mma_step=0;mma_step<BK/16;++mma_step) {
                const int frag_k=mma_step*16; // Local K start: 0, then 16.
                #pragma unroll
                for (int i=0;i<4;++i)
                    load_a_fast(a_frag[i],&sA[read_buf][0][0],
                                      warp_row+i*16,frag_k,lane);
                #pragma unroll
                for (int j=0;j<2;++j)
                    load_b_fast(b_frag[j],&sB[read_buf][0][0],
                                      warp_col+j*16,frag_k,lane);
                // B's x4 fragments are now ordered P,Q,R,S.
                // The first N8 uses registers (0,1); the second uses (2,3).
                // A, shared swizzle, MMA count and accumulator coordinates are retained.
                #pragma unroll
                for (int i=0;i<4;++i) {
                    #pragma unroll
                    for (int j=0;j<4;++j)
                        mma_m16n8k16(c_frag[i][j],a_frag[i],
                                     b_frag[j/2][(j%2)*2],b_frag[j/2][(j%2)*2+1]);
                }

                // Same far tile and group as step22, now after the first K16 compute.
                // The loop is unrolled: mma_step==0 does not add a runtime branch.
                // far_buf is a free slot, distinct from the current read_buf.
                if (mma_step==0 && has_far) {
                    const int far_buf=(read_buf==0) ? 3 : read_buf-1;
                    prefetch_fast(A,B,&sA[far_buf][0][0],&sB[far_buf][0][0],
                                       tid,m_base,n_base,far_k,M,N,K);
                    cp_async_commit_group();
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
        }
    }

    // The final loop boundary has completed before this phase starts:
    // - all threads drained their cp.async groups;
    // - all warps finished reading the last A/B stage.
    // C accumulators are still held in registers, so input bytes can be reused.
    auto& sC=storage.output;
    // Explicit PTX accumulator mapping, materialized into the same C scratch.
    // Each lane owns two adjacent columns in each of two rows, eight apart.
    #pragma unroll
    for (int i=0;i<4;++i) {
        #pragma unroll
        for (int j=0;j<4;++j) {
            const int row=warp_row+i*16+lane/4;
            const int col=warp_col+j*8+(lane%4)*2;
            *reinterpret_cast<float2*>(&sC[row][col])=
                make_float2(c_frag[i][j][0],c_frag[i][j][1]);
            *reinterpret_cast<float2*>(&sC[row+8][col])=
                make_float2(c_frag[i][j][2],c_frag[i][j][3]);
        }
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
    std::vector<half> h_got(count_C), h_ref(count_C);
    std::mt19937 rng(7);
    fill_input(h_A, rng);
    fill_input(h_B, rng);

    half *d_A, *d_B, *d_got, *d_ref;
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_A), bytes_A));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_B), bytes_B));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_got), bytes_C));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_ref), bytes_C));
    CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), bytes_A, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), bytes_B, cudaMemcpyHostToDevice));






    constexpr int shared_bytes=65536,candidate_shared_bytes=65536;
    const bool fast_path=M%128==0 && N%128==0 && K%128==0;
    const dim3 block(16,16), grid((N+127)/128,(M+127)/128);
    auto launch=[&](int version) {
        if (version==1 && fast_path) {
            gemm_mma_swizzle_static4_s4<<<grid,block,candidate_shared_bytes,stream>>>(d_A,d_B,d_got,M,N,K);
        } else {
            gemm_mma_swizzle_midprefetch_s4<<<grid,block,shared_bytes,stream>>>(d_A,d_B,d_got,M,N,K);
        }
        CUDA_CHECK(cudaGetLastError());
    };
    CUDA_CHECK(cudaFuncSetAttribute(gemm_mma_swizzle_midprefetch_s4,
                                   cudaFuncAttributeMaxDynamicSharedMemorySize,shared_bytes));
    CUDA_CHECK(cudaFuncSetAttribute(gemm_mma_swizzle_midprefetch_s4,
                                   cudaFuncAttributePreferredSharedMemoryCarveout,
                                   cudaSharedmemCarveoutMaxShared));
    CUDA_CHECK(cudaFuncSetAttribute(gemm_mma_swizzle_static4_s4,
                                   cudaFuncAttributeMaxDynamicSharedMemorySize,candidate_shared_bytes));
    CUDA_CHECK(cudaFuncSetAttribute(gemm_mma_swizzle_static4_s4,
                                   cudaFuncAttributePreferredSharedMemoryCarveout,
                                   cudaSharedmemCarveoutMaxShared));
    cudaFuncAttributes base_attr{},candidate_attr{};
    CUDA_CHECK(cudaFuncGetAttributes(&base_attr,gemm_mma_swizzle_midprefetch_s4));
    CUDA_CHECK(cudaFuncGetAttributes(&candidate_attr,gemm_mma_swizzle_static4_s4));
    std::printf("compiled step25: REG=%d, LOCAL=%zu, STATIC_SHARED=%zu, DYNAMIC_SHARED=%d bytes\n",
                base_attr.numRegs,base_attr.localSizeBytes,base_attr.sharedSizeBytes,shared_bytes);
    std::printf("compiled step29: REG=%d, LOCAL=%zu, STATIC_SHARED=%zu, DYNAMIC_SHARED=%d bytes\n",
                candidate_attr.numRegs,candidate_attr.localSizeBytes,candidate_attr.sharedSizeBytes,candidate_shared_bytes);
    int base_blocks=0,candidate_blocks=0;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &base_blocks,gemm_mma_swizzle_midprefetch_s4,256,shared_bytes));
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &candidate_blocks,gemm_mma_swizzle_static4_s4,256,candidate_shared_bytes));
    std::printf("Occupancy API: step25=%d CTA/SM, step29=%d CTA/SM (resource limits)\n",
                base_blocks,candidate_blocks);
    std::printf("Both CTA128x128/K32/.cg/warp64x32/256 threads/four buffers/original B\n");
    std::printf("step25: runtime slot rotation; step29: compile-time four-slot rotation\n");
    std::printf("step29 dispatch: %s\n",fast_path?"aligned fast path":"step25 fallback for this shape");
    auto blas=[&] {run_cublas(handle,d_A,d_B,d_ref,M,N,K);};
    const char* names[]={"step25","step29"};
    blas();
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaMemcpy(h_ref.data(),d_ref,bytes_C,cudaMemcpyDeviceToHost));
    bool correct=true;
    for (int version=0;version<2;++version) {
        CUDA_CHECK(cudaMemsetAsync(d_got,0xff,bytes_C,stream));
        launch(version);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaMemcpy(h_got.data(),d_got,bytes_C,cudaMemcpyDeviceToHost));
        std::printf("%s vs cuBLAS:\n",names[version]);
        const bool passed=check_result(h_got,h_ref,N);
        correct=passed&&correct;
    }
    if (correct) {
        const float ms_base=benchmark_ms([&]{launch(0);},stream,warmup,iters);
        const float ms_candidate=benchmark_ms([&]{launch(1);},stream,warmup,iters);
        const float blas_ms=benchmark_ms(blas,stream,warmup,iters);
        if (std::getenv("GEMM_ABBA")) for (int round=0;round<3;++round) {
            float a=benchmark_ms([&]{launch(0);},stream,1,iters);
            float b=benchmark_ms([&]{launch(1);},stream,1,iters);
            float c=benchmark_ms([&]{launch(1);},stream,1,iters);
            float d=benchmark_ms([&]{launch(0);},stream,1,iters);
            std::printf("ABBA %d base %.6f candidate %.6f speedup %.4f\n",round,(a+d)/2,(b+c)/2,(a+d)/(b+c));
        }
        const double flops=2.0*M*N*K;
        auto tflops=[&](double ms){return flops/(ms*1.0e9);};
        std::printf("work: %.3f GFLOP per GEMM\n",flops/1.0e9);
        std::printf("All table rows start with original row-major A[M,K] and B[N,K].\n");
        std::printf("%-20s %12s %12s\n","implementation","ms/GEMM","TFLOP/s");
        std::printf("%-20s %12.6f %12.3f\n","step25",ms_base,tflops(ms_base));
        std::printf("%-20s %12.6f %12.3f\n","step29",ms_candidate,tflops(ms_candidate));
        std::printf("%-20s %12.6f %12.3f\n","cuBLAS",blas_ms,tflops(blas_ms));
        std::printf("step25_ms / step29_ms = %.3f; step29 / cuBLAS throughput = %.2f%%\n",
                    ms_base/ms_candidate,100.0*blas_ms/ms_candidate);
    } else {
        std::printf("Timing skipped because a correctness check failed.\n");
    }

    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_got));
    CUDA_CHECK(cudaFree(d_ref));
    BLAS_CHECK(cublasDestroy(handle));
    CUDA_CHECK(cudaStreamDestroy(stream));
    return correct ? EXIT_SUCCESS : EXIT_FAILURE;
}
