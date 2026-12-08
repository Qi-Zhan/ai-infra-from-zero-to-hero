# CUDA GEMM 逐步优化

从一个线程算一个输出，到用 Tensor Core 做矩阵乘加。`step0.cu` 到 `step32.cu` 记录了在 NVIDIA A800（SM80）上优化同一个 FP16 GEMM 的过程。固定 `M = N = 5376, K = 2048`，FP32 累加。最终达到 **240.2 TFLOP/s**，约为同机 cuBLAS 的 **98.4%**。

![从 step0 到 step29 的 GEMM 性能，与 cuBLAS 对照](assets/gemm-performance.png)

每一步都可以单独编译运行。以最后一步为例：

```bash
nvcc -O3 -std=c++17 -arch=sm_80 step32.cu -lcublas -o gemm_step32
./gemm_step32 5376 5376 2048 20
```
