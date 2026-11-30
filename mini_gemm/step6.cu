#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>

#include <algorithm>
#include <unistd.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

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

// Step 5: CTA=(32,32), block=(16,16), TK=16.
// Retain the adjacent 2x2 register tile and the unrolled K16 loop.
// Eight warps in this CTA reuse one BT[16][32] shared tile.
__global__ void gemm_cta32x32(const half* A, const half* BT, half* C,
                              int M, int N, int K) {
    constexpr int TM = 32;
    constexpr int TN = 32;
    constexpr int TK = 16;
    constexpr int THREADS = 16 * 16;
    __shared__ half sA[TM][TK];
    __shared__ half sBT[TK][TN];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * blockDim.x + tx;
    const int m_base = blockIdx.y * TM;
    const int n_base = blockIdx.x * TN;

    // Local coordinates inside the 32x32 CTA output tile.
    const int r0 = 2 * ty;
    const int r1 = r0 + 1;
    const int c0 = 2 * tx;
    const int c1 = c0 + 1;
    const int m0 = m_base + r0;
    const int m1 = m_base + r1;
    const int n0 = n_base + c0;
    const int n1 = n_base + c1;
    const half zero = __float2half_rn(0.0f);
    float acc00 = 0.0f, acc01 = 0.0f;
    float acc10 = 0.0f, acc11 = 0.0f;

    for (int k_base = 0; k_base < K; k_base += TK) {
        // 256 threads fill A[32][16]: two entries per thread.
        // The row-major traversal uses the load's linear index, independent
        // of the four output coordinates owned by this thread.
        #pragma unroll
        for (int part = 0; part < TM * TK / THREADS; ++part) {
            const int index = tid + part * THREADS;
            const int row = index / TK;
            const int col = index % TK;
            const int gm = m_base + row;
            const int gk = k_base + col;
            sA[row][col] = (gm < M && gk < K)
                ? A[static_cast<size_t>(gm) * K + gk] : zero;
        }

        // 256 threads fill BT[16][32]: two entries per thread.
        #pragma unroll
        for (int part = 0; part < TK * TN / THREADS; ++part) {
            const int index = tid + part * THREADS;
            const int row = index / TN;
            const int col = index % TN;
            const int gk = k_base + row;
            const int gn = n_base + col;
            sBT[row][col] = (gk < K && gn < N)
                ? BT[static_cast<size_t>(gk) * N + gn] : zero;
        }
        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < TK; ++kk) {
            const float a0 = __half2float(sA[r0][kk]);
            const float a1 = __half2float(sA[r1][kk]);
            const float b0 = __half2float(sBT[kk][c0]);
            const float b1 = __half2float(sBT[kk][c1]);
            acc00 = fmaf(a0, b0, acc00);
            acc01 = fmaf(a0, b1, acc01);
            acc10 = fmaf(a1, b0, acc10);
            acc11 = fmaf(a1, b1, acc11);
        }
        __syncthreads();
    }

    if (m0 < M && n0 < N)
        C[static_cast<size_t>(m0) * N + n0] = __float2half_rn(acc00);
    if (m0 < M && n1 < N)
        C[static_cast<size_t>(m0) * N + n1] = __float2half_rn(acc01);
    if (m1 < M && n0 < N)
        C[static_cast<size_t>(m1) * N + n0] = __float2half_rn(acc10);
    if (m1 < M && n1 < N)
        C[static_cast<size_t>(m1) * N + n1] = __float2half_rn(acc11);
}

// Step 6 candidate: CTA=(64,64), block=(16,16), BK=16.
// Each thread computes four adjacent rows and four adjacent columns.
// 256 threads, 16 FP32 accumulators per thread, 4352 bytes of shared memory.
// A row has two padding half elements to separate the row broadcasts of
// adjacent threadIdx.y groups across banks. Logical A remains [64][16].
__global__ void gemm_cta64x64_reg4(const half* A, const half* BT, half* C,
                                  int M, int N, int K) {
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int BK = 16;
    constexpr int RM = 4;
    constexpr int RN = 4;
    constexpr int THREADS = 16 * 16;
    constexpr int A_PAD = 2;
    __shared__ half sA[BM][BK + A_PAD];
    __shared__ half sBT[BK][BN];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * blockDim.x + tx;
    const int m_base = blockIdx.y * BM;
    const int n_base = blockIdx.x * BN;
    const int r_base = RM * ty;
    const int c_base = RN * tx;
    const half zero = __float2half_rn(0.0f);
    float acc[RM][RN] = {};

    for (int k_base = 0; k_base < K; k_base += BK) {
        // Each thread loads four logical A elements. Padding is never read.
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

        // Each thread loads four BT elements, traversing the logical tile.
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
        __syncthreads();

        // Each k loads 4 A + 4 BT operands and updates 16 accumulators.
        #pragma unroll
        for (int kk = 0; kk < BK; ++kk) {
            float a[RM];
            float b[RN];
            #pragma unroll
            for (int i = 0; i < RM; ++i)
                a[i] = __half2float(sA[r_base + i][kk]);
            #pragma unroll
            for (int j = 0; j < RN; ++j)
                b[j] = __half2float(sBT[kk][c_base + j]);
            #pragma unroll
            for (int i = 0; i < RM; ++i) {
                #pragma unroll
                for (int j = 0; j < RN; ++j)
                    acc[i][j] = fmaf(a[i], b[j], acc[i][j]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < RM; ++i) {
        const int gm = m_base + r_base + i;
        #pragma unroll
        for (int j = 0; j < RN; ++j) {
            const int gn = n_base + c_base + j;
            if (gm < M && gn < N)
                C[static_cast<size_t>(gm) * N + gn] = __float2half_rn(acc[i][j]);
        }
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
    const dim3 grid_base((N + 31) / 32, (M + 31) / 32);
    const dim3 grid_candidate((N + 63) / 64, (M + 63) / 64);
    const dim3 transpose_block(32, 8);
    const dim3 transpose_grid((K + transpose_block.x - 1) / transpose_block.x,
                              (N + transpose_block.y - 1) / transpose_block.y);
    auto transpose = [&] {
        transpose_B<<<transpose_grid, transpose_block, 0, stream>>>(d_B, d_BT, N, K);
        CUDA_CHECK(cudaGetLastError());
    };
    auto baseline = [&] {
        gemm_cta32x32<<<grid_base, block_base, 0, stream>>>(d_A, d_BT, d_got, M, N, K);
        CUDA_CHECK(cudaGetLastError());
    };
    auto candidate = [&] {
        gemm_cta64x64_reg4<<<grid_candidate, block_candidate, 0, stream>>>(d_A, d_BT, d_got, M, N, K);
        CUDA_CHECK(cudaGetLastError());
    };
    auto blas = [&] { run_cublas(handle, d_A, d_B, d_ref, M, N, K); };
    auto prepare_then_candidate = [&] { transpose(); candidate(); };
    std::printf("K tile=16, inner loops unrolled\n");
    std::printf("CTA 32x32, thread 2x2: grid=(%u,%u), block=(%u,%u), shared=2048 bytes\n",
                grid_base.x, grid_base.y, block_base.x, block_base.y);
    std::printf("CTA 64x64, thread 4x4: grid=(%u,%u), block=(%u,%u), shared=4352 bytes\n",
                grid_candidate.x, grid_candidate.y, block_candidate.x, block_candidate.y);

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
        std::printf("gemm_cta32x32 vs cuBLAS:\n");
        const bool baseline_correct = check_result(h_got, h_ref, N);

        CUDA_CHECK(cudaMemsetAsync(d_got, 0xff, bytes_C, stream));
        candidate();
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaMemcpy(h_got.data(), d_got, bytes_C, cudaMemcpyDeviceToHost));
        std::printf("gemm_cta64x64_reg4 vs cuBLAS:\n");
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
        std::printf("%-20s %12s %12s\n", "implementation", "ms/GEMM", "TFLOP/s");
        std::printf("%-20s %12.6f %12.3f\n", "gemm_cta32x32", baseline_ms, tflops(baseline_ms));
        std::printf("%-20s %12.6f %12.3f\n", "gemm_cta64x64_reg4", candidate_ms, tflops(candidate_ms));
        std::printf("%-20s %12.6f %12.3f\n", "cuBLAS", blas_ms, tflops(blas_ms));
        std::printf("transpose_B GPU time: %.6f ms\n", transpose_ms);
        std::printf("transpose_B + gemm_cta64x64_reg4 GPU interval: %.6f ms\n", pair_ms);
        std::printf("gemm_cta32x32_ms / gemm_cta64x64_reg4_ms = %.3f\n", baseline_ms / candidate_ms);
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