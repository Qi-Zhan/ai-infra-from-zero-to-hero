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

// Step 1 baseline: one output per thread, row-major BT [K,N].
__global__ void gemm_bt(const half* A, const half* BT, half* C,
                        int M, int N, int K) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    const int m = blockIdx.y * blockDim.y + threadIdx.y;
    if (m >= M || n >= N) return;

    float acc = 0.0f;
    for (int k = 0; k < K; ++k) {
        const size_t bt_index = static_cast<size_t>(k) * N + n;
        const float a = __half2float(A[static_cast<size_t>(m) * K + k]);
        const float b = __half2float(BT[bt_index]);
        acc = fmaf(a, b, acc);
    }
    C[static_cast<size_t>(m) * N + n] = __float2half_rn(acc);
}

// Completed step 2 baseline: two rows per thread.
__global__ void gemm_reg2(const half* A, const half* BT, half* C,
                          int M, int N, int K) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    const int row_pair = blockIdx.y * blockDim.y + threadIdx.y;

    const int m0 = 2 * row_pair;
    const int m1 = m0 + 1;
    if (n >= N || m0 >= M) return;
    const bool valid1 = m1 < M;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (int k = 0; k < K; ++k) {
        // One BT load/conversion is shared by both accumulators.
        const float b = __half2float(BT[static_cast<size_t>(k) * N + n]);
        const float a0 = __half2float(A[static_cast<size_t>(m0) * K + k]);
        acc0 = fmaf(a0, b, acc0);

        if (valid1) {
            const float a1 = __half2float(A[static_cast<size_t>(m1) * K + k]);
            acc1 = fmaf(a1, b, acc1);
        }
    }

    C[static_cast<size_t>(m0) * N + n] = __float2half_rn(acc0);
    if (valid1) {
        C[static_cast<size_t>(m1) * N + n] = __float2half_rn(acc1);
    }
}

// Step 3: cooperative shared-memory tiles, keeping two outputs per thread.
// Launch contract: block=(32,8). CTA output: 16 rows x 32 columns.
// K tile: 16. Each thread fills one A element and two BT elements.
// Boundary data is zero-filled. Every thread participates in both barriers.
__global__ void gemm_smem(const half* A, const half* BT, half* C,
                          int M, int N, int K) {
    constexpr int TM = 16;
    constexpr int TN = 32;
    constexpr int TK = 16;
    __shared__ half sA[TM][TK];
    __shared__ half sBT[TK][TN];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * blockDim.x + tx;
    const int m_base = blockIdx.y * TM;
    const int n_base = blockIdx.x * TN;
    const int n = n_base + tx;
    const int m0 = m_base + 2 * ty;
    const int m1 = m0 + 1;
    const half zero = __float2half_rn(0.0f);
    float acc0 = 0.0f;
    float acc1 = 0.0f;

    for (int k_base = 0; k_base < K; k_base += TK) {
        // 256 threads fill all 256 entries of sA[16][16], one each.
        const int a_row = tid / TM;  // local row from tid
        const int a_col = tid % TM;  // local column from tid
        const int global_a_row = m_base + a_row;
        const int global_a_col = k_base + a_col;
        sA[a_row][a_col] = (global_a_row < M && global_a_col < K)
            ? A[static_cast<size_t>(global_a_row) * K + global_a_col]
            : zero;

        // 256 threads fill 512 entries of sBT[16][32], two each.
        #pragma unroll
        for (int part = 0; part < 2; ++part) {
            const int b_row = part + ty * 2;  // row from ty, part
            const int global_b_row = k_base + b_row;
            sBT[b_row][tx] = (global_b_row < K && n < N)
                ? BT[static_cast<size_t>(global_b_row) * N + n]
                : zero;
        }

        __syncthreads();  // publish this tile to the CTA

        // Keep this first shared-memory version's inner loop explicit.
        #pragma unroll
        for (int kk = 0; kk < TK; ++kk) {
            const float a0 = __half2float(sA[2*ty][kk]);
            const float a1 = __half2float(sA[2*ty+1][kk]);
            const float b = __half2float(sBT[kk][tx]);
            acc0 = fmaf(a0, b, acc0);
            acc1 = fmaf(a1, b, acc1);
        }

        __syncthreads();  // release tile before overwriting it
    }

    if (m0 < M && n < N) {
        C[static_cast<size_t>(m0) * N + n] = __float2half_rn(acc0);
    }
    if (m1 < M && n < N) {
        C[static_cast<size_t>(m1) * N + n] = __float2half_rn(acc1);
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



    const dim3 block(32, 8);
    const dim3 grid((N + 31) / 32, (M + 15) / 16);
    const dim3 transpose_grid((K + block.x - 1) / block.x,
                              (N + block.y - 1) / block.y);
    auto transpose = [&] {
        transpose_B<<<transpose_grid, block, 0, stream>>>(d_B, d_BT, N, K);
        CUDA_CHECK(cudaGetLastError());
    };
    auto reg2 = [&] {
        gemm_reg2<<<grid, block, 0, stream>>>(d_A, d_BT, d_got, M, N, K);
        CUDA_CHECK(cudaGetLastError());
    };
    auto smem = [&] {
        gemm_smem<<<grid, block, 0, stream>>>(d_A, d_BT, d_got, M, N, K);
        CUDA_CHECK(cudaGetLastError());
    };
    auto blas = [&] { run_cublas(handle, d_A, d_B, d_ref, M, N, K); };
    auto prepare_then_smem = [&] { transpose(); smem(); };
    std::printf("grid=(%u,%u), block=(%u,%u), CTA=(16,32), K tile=16\n",
                grid.x, grid.y, block.x, block.y);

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
        reg2();
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaMemcpy(h_got.data(), d_got, bytes_C, cudaMemcpyDeviceToHost));
        std::printf("gemm_reg2 vs cuBLAS:\n");
        const bool reg2_correct = check_result(h_got, h_ref, N);

        CUDA_CHECK(cudaMemsetAsync(d_got, 0xff, bytes_C, stream));
        smem();
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaMemcpy(h_got.data(), d_got, bytes_C, cudaMemcpyDeviceToHost));
        std::printf("gemm_smem vs cuBLAS:\n");
        const bool smem_correct = check_result(h_got, h_ref, N);
        correct = reg2_correct && smem_correct;
    }

    if (correct) {
        const float reg2_ms = benchmark_ms(reg2, stream, warmup, iters);
        const float smem_ms = benchmark_ms(smem, stream, warmup, iters);
        const float blas_ms = benchmark_ms(blas, stream, warmup, iters);
        const float transpose_ms = benchmark_ms(transpose, stream, warmup, iters);
        const float pair_ms = benchmark_ms(prepare_then_smem, stream, warmup, iters);
        const double flops = 2.0 * M * N * K;
        auto tflops = [&](double ms) { return flops / (ms * 1.0e9); };
        std::printf("work: %.3f GFLOP per GEMM\n", flops / 1.0e9);
        std::printf("%-14s %12s %12s\n", "implementation", "ms/GEMM", "TFLOP/s");
        std::printf("%-14s %12.6f %12.3f\n", "gemm_reg2", reg2_ms, tflops(reg2_ms));
        std::printf("%-14s %12.6f %12.3f\n", "gemm_smem", smem_ms, tflops(smem_ms));
        std::printf("%-14s %12.6f %12.3f\n", "cuBLAS", blas_ms, tflops(blas_ms));
        std::printf("transpose_B GPU time: %.6f ms\n", transpose_ms);
        std::printf("transpose_B + gemm_smem GPU interval: %.6f ms\n", pair_ms);
        std::printf("gemm_reg2_ms / gemm_smem_ms = %.3f\n", reg2_ms / smem_ms);
    } else {
        std::printf("Timing skipped. Check the seven shared-memory expressions.\n");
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