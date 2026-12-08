// Step31: mainloop tail peeling + hoisted shared-memory addresses on top of step30.
// Same CTA128x128, warp64x32, K32, four shared stages, 256 threads, 64KiB.
// Fast path: M,N,K are multiples of 128. Other shapes use the step25 fallback.
// Peeling the final K128 group eliminates all per-slot runtime branches inside
// the hot mainloop; precomputing shared byte addresses removes per-slot IMAD.SHL.
// Set GEMM_ABBA=1 to print three additional interleaved timing groups.

#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <unistd.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

static void check_cuda(cudaError_t status, const char* expr, int line) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "CUDA line %d: %s: %s\n", line, expr, cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}

static void check_cublas(cublasStatus_t status, const char* expr, int line) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "cuBLAS line %d: %s: status=%d\n", line, expr, static_cast<int>(status));
        std::exit(EXIT_FAILURE);
    }
}

#define CUDA_CHECK(expr) check_cuda((expr), #expr, __LINE__)
#define BLAS_CHECK(expr) check_cublas((expr), #expr, __LINE__)

__device__ __forceinline__ void copy16_async_addr(unsigned int shared_addr, const half* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(shared_addr), "l"(src) : "memory");
}
__device__ __forceinline__ void copy16_async(half* dst, const half* src) {
    copy16_async_addr(static_cast<unsigned int>(__cvta_generic_to_shared(dst)), src);
}
__device__ __forceinline__ void cp_async_commit_group() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
__device__ __forceinline__ void cp_async_wait_group0() { asm volatile("cp.async.wait_group 0;\n" ::: "memory"); }
__device__ __forceinline__ void cp_async_wait_group1() { asm volatile("cp.async.wait_group 1;\n" ::: "memory"); }
__device__ __forceinline__ void cp_async_wait_group2() { asm volatile("cp.async.wait_group 2;\n" ::: "memory"); }
__device__ __forceinline__ int swizzle_fast(int row, int col) { return col ^ (((row >> 1) & 3) << 3); }

__device__ __forceinline__ void ldmatrix_x4(unsigned (&frag)[4], unsigned int addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(frag[0]), "=r"(frag[1]), "=r"(frag[2]), "=r"(frag[3])
                 : "r"(addr) : "memory");
}

__device__ __forceinline__ void mma_m16n8k16(
    float (&d)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void prefetch_k32_swizzle_async(
    const half* A, const half* B, half* stage_A, half* stage_B,
    int tid, int m_base, int n_base, int k_base, int M, int N, int K) {
    constexpr int VEC = 8, LD = 32, THREADS = 256;
    const half zero = __float2half_rn(0.0f);
    #pragma unroll
    for (int part = 0; part < 2; ++part) {
        const int vector_id = tid + part * THREADS;
        const int row = vector_id / 4;
        const int col = (vector_id % 4) * 8;
        const int physical_col = swizzle_fast(row, col);
        const int gm = m_base + row, gn = n_base + row, gk = k_base + col;
        half* dst_A = stage_A + row * LD + physical_col;
        half* dst_B = stage_B + row * LD + physical_col;
        if (gm < M && gk + VEC <= K && K % VEC == 0) {
            copy16_async(dst_A, A + static_cast<size_t>(gm) * K + gk);
        } else {
            #pragma unroll
            for (int i = 0; i < VEC; ++i)
                dst_A[i] = (gm < M && gk + i < K) ? A[static_cast<size_t>(gm) * K + gk + i] : zero;
        }
        if (gn < N && gk + VEC <= K && K % VEC == 0) {
            copy16_async(dst_B, B + static_cast<size_t>(gn) * K + gk);
        } else {
            #pragma unroll
            for (int i = 0; i < VEC; ++i)
                dst_B[i] = (gn < N && gk + i < K) ? B[static_cast<size_t>(gn) * K + gk + i] : zero;
        }
    }
}

__device__ __forceinline__ void prefetch_fast(
    const half* A, const half* B, half* stage_A, half* stage_B,
    int tid, int m_base, int n_base, int k_base, int K) {
    #pragma unroll
    for (int part = 0; part < 2; ++part) {
        const int row = (tid + part * 256) / 4;
        const int col = (tid % 4) * 8;
        const int physical = swizzle_fast(row, col);
        copy16_async(stage_A + row * 32 + physical, A + static_cast<size_t>(m_base + row) * K + k_base + col);
        copy16_async(stage_B + row * 32 + physical, B + static_cast<size_t>(n_base + row) * K + k_base + col);
    }
}

__device__ __forceinline__ void load_a_fast(
    unsigned (&frag)[4], const half* stage, int tile_row, int tile_k, int lane) {
    const int row = tile_row + lane % 16;
    const int col = tile_k + (lane / 16) * 8;
    ldmatrix_x4(frag, static_cast<unsigned>(__cvta_generic_to_shared(stage + row * 32 + swizzle_fast(row, col))));
}

__device__ __forceinline__ void load_b_fast(
    unsigned (&frag)[4], const half* stage, int tile_row, int tile_k, int lane) {
    const int row = tile_row + (lane / 16) * 8 + lane % 8;
    const int col = tile_k + ((lane / 8) % 2) * 8;
    ldmatrix_x4(frag, static_cast<unsigned>(__cvta_generic_to_shared(stage + row * 32 + swizzle_fast(row, col))));
}

// General fallback kernel (step25) for arbitrary shapes.
__global__ __launch_bounds__(256, 2) void gemm_mma_swizzle_midprefetch_s4(
    const half* A, const half* B, half* C, int M, int N, int K) {
    constexpr int BM = 128, BN = 128, BK = 32, THREADS = 256;
    struct InputStorage { half sA[4][BM][32]; half sB[4][BN][32]; };
    union SharedStorage { InputStorage input; float output[BM][BN]; };
    extern __shared__ __align__(128) unsigned char smem[];
    SharedStorage& storage = *reinterpret_cast<SharedStorage*>(smem);
    auto& sA = storage.input.sA;
    auto& sB = storage.input.sB;

    const int tid = threadIdx.y * blockDim.x + threadIdx.x;
    const int warp_id = tid / 32, lane = tid % 32;
    const int warp_row = (warp_id / 4) * 64, warp_col = (warp_id % 4) * 32;
    const int m_base = blockIdx.y * BM, n_base = blockIdx.x * BN;

    unsigned a_frag[4][4], b_frag[2][4];
    float c_frag[4][4][4] = {};

    const int tiles = (K + BK - 1) / BK;
    for (int t = 0; t < 3 && t < tiles; ++t) {
        prefetch_k32_swizzle_async(A, B, &sA[t][0][0], &sB[t][0][0], tid, m_base, n_base, t * BK, M, N, K);
        cp_async_commit_group();
    }
    if (tiles >= 3) cp_async_wait_group2();
    else if (tiles == 2) cp_async_wait_group1();
    else cp_async_wait_group0();
    __syncthreads();

    int read_buf = 0;
    for (int k_base = 0; k_base < K; k_base += BK) {
        const int far_k = k_base + 3 * BK;
        const bool has_far = far_k < K;
        const bool has_next = k_base + BK < K;
        #pragma unroll
        for (int mma_step = 0; mma_step < 2; ++mma_step) {
            const int frag_k = mma_step * 16;
            #pragma unroll
            for (int i = 0; i < 4; ++i) load_a_fast(a_frag[i], &sA[read_buf][0][0], warp_row + i * 16, frag_k, lane);
            #pragma unroll
            for (int j = 0; j < 2; ++j) load_b_fast(b_frag[j], &sB[read_buf][0][0], warp_col + j * 16, frag_k, lane);
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    mma_m16n8k16(c_frag[i][j], a_frag[i], b_frag[j / 2][(j % 2) * 2], b_frag[j / 2][(j % 2) * 2 + 1]);
            if (mma_step == 0 && has_far) {
                const int far_buf = (read_buf == 0) ? 3 : read_buf - 1;
                prefetch_k32_swizzle_async(A, B, &sA[far_buf][0][0], &sB[far_buf][0][0], tid, m_base, n_base, far_k, M, N, K);
                cp_async_commit_group();
            }
        }
        if (has_next) {
            if (k_base + 3 * BK < K) cp_async_wait_group2();
            else if (k_base + 2 * BK < K) cp_async_wait_group1();
            else cp_async_wait_group0();
        }
        __syncthreads();
        read_buf = (read_buf == 3) ? 0 : read_buf + 1;
    }

    auto& sC = storage.output;
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int row = warp_row + i * 16 + lane / 4;
            const int col = warp_col + j * 8 + (lane % 4) * 2;
            *reinterpret_cast<float2*>(&sC[row][col]) = make_float2(c_frag[i][j][0], c_frag[i][j][1]);
            *reinterpret_cast<float2*>(&sC[row + 8][col]) = make_float2(c_frag[i][j][2], c_frag[i][j][3]);
        }
    __syncthreads();
    #pragma unroll
    for (int part = 0; part < BM * BN / THREADS; ++part) {
        const int index = tid + part * THREADS;
        const int row = index / BN, col = index % BN;
        const int gm = m_base + row, gn = n_base + col;
        if (gm < M && gn < N) C[static_cast<size_t>(gm) * N + gn] = __float2half_rn(sC[row][col]);
    }
}

// Baseline: step30 (vectorized epilogue, unpeeled mainloop).
__global__ __launch_bounds__(256, 2) void gemm_step30_base(
    const half* A, const half* B, half* C, int M, int N, int K) {
    constexpr int BM = 128, BN = 128, BK = 32;
    struct InputStorage { half sA[4][BM][32]; half sB[4][BN][32]; };
    union SharedStorage { InputStorage input; half output_f16[BM][BN + 8]; };
    extern __shared__ __align__(128) unsigned char smem[];
    SharedStorage& storage = *reinterpret_cast<SharedStorage*>(smem);
    auto& sA = storage.input.sA;
    auto& sB = storage.input.sB;

    const int tid = threadIdx.y * blockDim.x + threadIdx.x;
    const int warp_id = tid / 32, lane = tid % 32;
    const int warp_row = (warp_id / 4) * 64, warp_col = (warp_id % 4) * 32;
    const int m_base = blockIdx.y * BM, n_base = blockIdx.x * BN;

    unsigned a_frag[4][4], b_frag[2][4];
    float c_frag[4][4][4] = {};

    for (int t = 0; t < 3; ++t) {
        prefetch_fast(A, B, &sA[t][0][0], &sB[t][0][0], tid, m_base, n_base, t * BK, K);
        cp_async_commit_group();
    }
    cp_async_wait_group2();
    __syncthreads();

    for (int k_outer = 0; k_outer < K; k_outer += 4 * BK) {
        #pragma unroll
        for (int read_buf = 0; read_buf < 4; ++read_buf) {
            const int k_base = k_outer + read_buf * BK;
            const int far_k = k_base + 3 * BK;
            const bool has_far = far_k < K;
            const bool has_next = k_base + BK < K;
            #pragma unroll
            for (int mma_step = 0; mma_step < 2; ++mma_step) {
                const int frag_k = mma_step * 16;
                #pragma unroll
                for (int i = 0; i < 4; ++i) load_a_fast(a_frag[i], &sA[read_buf][0][0], warp_row + i * 16, frag_k, lane);
                #pragma unroll
                for (int j = 0; j < 2; ++j) load_b_fast(b_frag[j], &sB[read_buf][0][0], warp_col + j * 16, frag_k, lane);
                #pragma unroll
                for (int i = 0; i < 4; ++i)
                    #pragma unroll
                    for (int j = 0; j < 4; ++j)
                        mma_m16n8k16(c_frag[i][j], a_frag[i], b_frag[j / 2][(j % 2) * 2], b_frag[j / 2][(j % 2) * 2 + 1]);
                if (mma_step == 0 && has_far) {
                    const int far_buf = (read_buf == 0) ? 3 : read_buf - 1;
                    prefetch_fast(A, B, &sA[far_buf][0][0], &sB[far_buf][0][0], tid, m_base, n_base, far_k, K);
                    cp_async_commit_group();
                }
            }
            if (has_next) {
                if (k_base + 3 * BK < K) cp_async_wait_group2();
                else if (k_base + 2 * BK < K) cp_async_wait_group1();
                else cp_async_wait_group0();
            }
            __syncthreads();
        }
    }

    auto& sC = storage.output_f16;
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int row = warp_row + i * 16 + (lane >> 2);
            const int col = warp_col + j * 8 + (lane & 3) * 2;
            *reinterpret_cast<half2*>(&sC[row][col]) = __floats2half2_rn(c_frag[i][j][0], c_frag[i][j][1]);
            *reinterpret_cast<half2*>(&sC[row + 8][col]) = __floats2half2_rn(c_frag[i][j][2], c_frag[i][j][3]);
        }
    __syncthreads();
    const int col_v = (tid & 15) * 8;
    const int row_base = tid >> 4;
    #pragma unroll
    for (int step = 0; step < 8; ++step) {
        const int r = row_base + step * 16;
        *reinterpret_cast<uint4*>(C + static_cast<size_t>(m_base + r) * N + n_base + col_v) =
            *reinterpret_cast<const uint4*>(&sC[r][col_v]);
    }
}

// Candidate: step31 (mainloop tail peeling + hoisted shared & global base addresses).
__global__ __launch_bounds__(256, 2) void gemm_step31_peeled(
    const half* __restrict__ A, const half* __restrict__ B, half* __restrict__ C,
    int M, int N, int K) {
    constexpr int BM = 128, BN = 128, BK = 32;
    struct InputStorage { half sA[4][BM][32]; half sB[4][BN][32]; };
    union SharedStorage { InputStorage input; half output_f16[BM][BN + 8]; };
    static_assert(sizeof(SharedStorage) == 65536, "Unexpected shared-storage size");
    extern __shared__ __align__(128) unsigned char smem[];
    SharedStorage& storage = *reinterpret_cast<SharedStorage*>(smem);
    auto& sA = storage.input.sA;
    auto& sB = storage.input.sB;

    const int tid = threadIdx.y * blockDim.x + threadIdx.x;
    const int warp_id = tid / 32, lane = tid % 32;
    const int warp_row = (warp_id / 4) * 64, warp_col = (warp_id % 4) * 32;
    const int m_base = blockIdx.y * BM, n_base = blockIdx.x * BN;

    float c_frag[4][4][4] = {};

    // Precompute cp.async shared & global base addresses once outside the K loop.
    const int cp_col = (tid & 3) * 8;
    const int cp_row0 = tid >> 2;
    const int cp_row1 = (tid + 256) >> 2;
    const unsigned int smem_cp_a0 = static_cast<unsigned int>(__cvta_generic_to_shared(&sA[0][cp_row0][swizzle_fast(cp_row0, cp_col)]));
    const unsigned int smem_cp_a1 = static_cast<unsigned int>(__cvta_generic_to_shared(&sA[0][cp_row1][swizzle_fast(cp_row1, cp_col)]));
    const unsigned int smem_cp_b0 = static_cast<unsigned int>(__cvta_generic_to_shared(&sB[0][cp_row0][swizzle_fast(cp_row0, cp_col)]));
    const unsigned int smem_cp_b1 = static_cast<unsigned int>(__cvta_generic_to_shared(&sB[0][cp_row1][swizzle_fast(cp_row1, cp_col)]));
    constexpr unsigned int STAGE_BYTES = BM * 32 * sizeof(half); // 8192 B

    const half* gA0 = A + static_cast<size_t>(m_base + cp_row0) * K + cp_col;
    const half* gA1 = A + static_cast<size_t>(m_base + cp_row1) * K + cp_col;
    const half* gB0 = B + static_cast<size_t>(n_base + cp_row0) * K + cp_col;
    const half* gB1 = B + static_cast<size_t>(n_base + cp_row1) * K + cp_col;

    // Precompute ldmatrix shared base addresses for stage 0 (both k16 halves).
    unsigned int ld_a[2][4], ld_b[2][2];
    #pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
        const int fk = ks * 16;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = warp_row + i * 16 + (lane & 15);
            const int c = fk + (lane >> 4) * 8;
            ld_a[ks][i] = static_cast<unsigned int>(__cvta_generic_to_shared(&sA[0][r][swizzle_fast(r, c)]));
        }
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int r = warp_col + j * 16 + (lane >> 4) * 8 + (lane & 7);
            const int c = fk + ((lane >> 3) & 1) * 8;
            ld_b[ks][j] = static_cast<unsigned int>(__cvta_generic_to_shared(&sB[0][r][swizzle_fast(r, c)]));
        }
    }

    auto issue_prefetch = [&](int buf, int k_off) __attribute__((always_inline)) {
        const unsigned int off = buf * STAGE_BYTES;
        copy16_async_addr(smem_cp_a0 + off, gA0 + k_off);
        copy16_async_addr(smem_cp_b0 + off, gB0 + k_off);
        copy16_async_addr(smem_cp_a1 + off, gA1 + k_off);
        copy16_async_addr(smem_cp_b1 + off, gB1 + k_off);
        cp_async_commit_group();
    };

    auto compute_stage = [&](int read_buf, bool do_prefetch, int far_k) __attribute__((always_inline)) {
        const unsigned int stage_off = read_buf * STAGE_BYTES;
        const int far_buf = (read_buf == 0) ? 3 : read_buf - 1;
        unsigned a_frag[4][4], b_frag[2][4];
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) ldmatrix_x4(a_frag[i], ld_a[ks][i] + stage_off);
            #pragma unroll
            for (int j = 0; j < 2; ++j) ldmatrix_x4(b_frag[j], ld_b[ks][j] + stage_off);
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    mma_m16n8k16(c_frag[i][j], a_frag[i], b_frag[j / 2][(j % 2) * 2], b_frag[j / 2][(j % 2) * 2 + 1]);
            if (ks == 0 && do_prefetch) issue_prefetch(far_buf, far_k);
        }
    };

    // Prologue: prefetch first 3 K32 stages.
    #pragma unroll
    for (int t = 0; t < 3; ++t) issue_prefetch(t, t * BK);
    cp_async_wait_group2();
    __syncthreads();

    // Steady-state branchless mainloop: every slot unconditionally prefetches & waits group 2.
    const int k_main_end = K - 4 * BK;
    for (int k_outer = 0; k_outer < k_main_end; k_outer += 4 * BK) {
        #pragma unroll
        for (int read_buf = 0; read_buf < 4; ++read_buf) {
            compute_stage(read_buf, true, k_outer + (read_buf + 3) * BK);
            cp_async_wait_group2();
            __syncthreads();
        }
    }

    // Peeled final K128 group: compile-time known prefetch & drain schedule.
    compute_stage(0, true, k_main_end + 3 * BK);
    cp_async_wait_group2();
    __syncthreads();

    compute_stage(1, false, 0);
    cp_async_wait_group1();
    __syncthreads();

    compute_stage(2, false, 0);
    cp_async_wait_group0();
    __syncthreads();

    compute_stage(3, false, 0);
    __syncthreads();

    // Vectorized epilogue: padded half sC[128][136] + 16B uint4 global stores.
    auto& sC = storage.output_f16;
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int row = warp_row + i * 16 + (lane >> 2);
            const int col = warp_col + j * 8 + (lane & 3) * 2;
            *reinterpret_cast<half2*>(&sC[row][col]) = __floats2half2_rn(c_frag[i][j][0], c_frag[i][j][1]);
            *reinterpret_cast<half2*>(&sC[row + 8][col]) = __floats2half2_rn(c_frag[i][j][2], c_frag[i][j][3]);
        }
    __syncthreads();
    const int col_v = (tid & 15) * 8;
    const int row_base = tid >> 4;
    #pragma unroll
    for (int step = 0; step < 8; ++step) {
        const int r = row_base + step * 16;
        *reinterpret_cast<uint4*>(C + static_cast<size_t>(m_base + r) * N + n_base + col_v) =
            *reinterpret_cast<const uint4*>(&sC[r][col_v]);
    }
}

static void run_cublas(cublasHandle_t handle, const half* A, const half* B, half* C, int M, int N, int K) {
    const float alpha = 1.0f, beta = 0.0f;
    BLAS_CHECK(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K,
                            &alpha, B, CUDA_R_16F, K, A, CUDA_R_16F, K,
                            &beta, C, CUDA_R_16F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
}

static void fill_input(std::vector<half>& values, std::mt19937& rng) {
    std::uniform_int_distribution<int> dist(-4, 4);
    for (half& value : values) value = __float2half_rn(static_cast<float>(dist(rng)) / 8.0f);
}

static bool check_result(const std::vector<half>& got, const std::vector<half>& ref, int N) {
    size_t mismatches = 0;
    float max_abs_error = 0.0f;
    for (size_t i = 0; i < got.size(); ++i) {
        const float x = __half2float(got[i]), y = __half2float(ref[i]);
        const bool finite = std::isfinite(x) && std::isfinite(y);
        if (finite) max_abs_error = std::max(max_abs_error, std::fabs(x - y));
        if (!finite || x != y) {
            if (mismatches < 5)
                std::printf("mismatch [%zu,%zu]: got=%g ref=%g\n", i / static_cast<size_t>(N), i % N, x, y);
            ++mismatches;
        }
    }
    std::printf("correctness: %s, mismatches=%zu/%zu, max_abs_error=%g\n",
                mismatches == 0 ? "PASS" : "FAIL", mismatches, got.size(), max_abs_error);
    return mismatches == 0;
}

template <class Launch>
static float benchmark_ms(Launch launch, cudaStream_t stream, int warmup, int iters) {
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

    std::printf("GPU=%s, SMs=%d, cuBLAS=%d\n", prop.name, prop.multiProcessorCount, cublas_version);
    std::printf("M=%d N=%d K=%d, warmup=%d iters=%d\n", M, N, K, warmup, iters);

    const size_t count_A = static_cast<size_t>(M) * K;
    const size_t count_B = static_cast<size_t>(N) * K;
    const size_t count_C = static_cast<size_t>(M) * N;
    std::vector<half> h_A(count_A), h_B(count_B), h_got(count_C), h_ref(count_C);
    std::mt19937 rng(7);
    fill_input(h_A, rng);
    fill_input(h_B, rng);

    half *d_A, *d_B, *d_got, *d_ref;
    CUDA_CHECK(cudaMalloc(&d_A, count_A * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_B, count_B * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_got, count_C * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_ref, count_C * sizeof(half)));
    CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), count_A * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), count_B * sizeof(half), cudaMemcpyHostToDevice));

    constexpr int shared_bytes = 65536;
    const bool fast_path = M % 128 == 0 && N % 128 == 0 && K % 128 == 0;
    const dim3 block(16, 16), grid((N + 127) / 128, (M + 127) / 128);

    auto configure = [&](auto kernel) {
        CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, shared_bytes));
        CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
    };
    configure(gemm_mma_swizzle_midprefetch_s4);
    configure(gemm_step30_base);
    configure(gemm_step31_peeled);

    auto launch = [&](int version) {
        if (!fast_path) {
            gemm_mma_swizzle_midprefetch_s4<<<grid, block, shared_bytes, stream>>>(d_A, d_B, d_got, M, N, K);
        } else if (version == 0) {
            gemm_step30_base<<<grid, block, shared_bytes, stream>>>(d_A, d_B, d_got, M, N, K);
        } else {
            gemm_step31_peeled<<<grid, block, shared_bytes, stream>>>(d_A, d_B, d_got, M, N, K);
        }
        CUDA_CHECK(cudaGetLastError());
    };

    auto print_attr = [&](const char* tag, auto kernel) {
        cudaFuncAttributes attr{};
        int occ = 0;
        CUDA_CHECK(cudaFuncGetAttributes(&attr, kernel));
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, kernel, 256, shared_bytes));
        std::printf("compiled %-10s: REG=%d, LOCAL=%zu, OCC=%d CTA/SM\n",
                    tag, attr.numRegs, attr.localSizeBytes, occ);
    };
    print_attr("step30", gemm_step30_base);
    print_attr("step31", gemm_step31_peeled);

    auto blas = [&] { run_cublas(handle, d_A, d_B, d_ref, M, N, K); };
    blas();
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaMemcpy(h_ref.data(), d_ref, count_C * sizeof(half), cudaMemcpyDeviceToHost));

    const char* names[] = {"step30", "step31"};
    bool correct = true;
    for (int v = 0; v < 2; ++v) {
        CUDA_CHECK(cudaMemsetAsync(d_got, 0xff, count_C * sizeof(half), stream));
        launch(v);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaMemcpy(h_got.data(), d_got, count_C * sizeof(half), cudaMemcpyDeviceToHost));
        std::printf("%s vs cuBLAS:\n", names[v]);
        correct = check_result(h_got, h_ref, N) && correct;
    }

    if (correct) {
        const float ms_base = benchmark_ms([&] { launch(0); }, stream, warmup, iters);
        const float ms_cand = benchmark_ms([&] { launch(1); }, stream, warmup, iters);
        const float blas_ms = benchmark_ms(blas, stream, warmup, iters);
        if (std::getenv("GEMM_ABBA")) {
            for (int round = 0; round < 3; ++round) {
                float a = benchmark_ms([&] { launch(0); }, stream, 1, iters);
                float b = benchmark_ms([&] { launch(1); }, stream, 1, iters);
                float c = benchmark_ms([&] { launch(1); }, stream, 1, iters);
                float d = benchmark_ms([&] { launch(0); }, stream, 1, iters);
                std::printf("ABBA %d base %.6f candidate %.6f speedup %.4f\n",
                            round, (a + d) / 2, (b + c) / 2, (a + d) / (b + c));
            }
        }
        const double flops = 2.0 * M * N * K;
        auto tflops = [&](double t) { return flops / (t * 1.0e9); };
        std::printf("%-20s %12s %12s %10s\n", "implementation", "ms/GEMM", "TFLOP/s", "%cuBLAS");
        std::printf("%-20s %12.6f %12.3f %9.2f%%\n", "step30", ms_base, tflops(ms_base), 100.0 * blas_ms / ms_base);
        std::printf("%-20s %12.6f %12.3f %9.2f%%\n", "step31", ms_cand, tflops(ms_cand), 100.0 * blas_ms / ms_cand);
        std::printf("%-20s %12.6f %12.3f %9.2f%%\n", "cuBLAS", blas_ms, tflops(blas_ms), 100.0);
    }

    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_got));
    CUDA_CHECK(cudaFree(d_ref));
    BLAS_CHECK(cublasDestroy(handle));
    CUDA_CHECK(cudaStreamDestroy(stream));
    return correct ? EXIT_SUCCESS : EXIT_FAILURE;
}
