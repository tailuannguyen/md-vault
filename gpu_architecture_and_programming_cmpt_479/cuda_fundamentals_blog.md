# What I'm learning about GPU computing with CUDA

I've been studying the fundamentals of GPU computing through CUDA: how work becomes threads, how those threads execute, and how memory access shapes performance. The ideas fit together around one question: how can we keep the GPU doing useful work?

## Organizing work into threads

A CUDA kernel is a function executed by many GPU threads. Threads form blocks, and blocks form a grid. For vector addition, a straightforward mapping gives each thread one output element:

```cpp
__global__ void add_vectors(const float* left, const float* right,
                           float* output, int count) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < count)
        output[index] = left[index] + right[index];
}
```

The index connects a thread's position to the data it owns. With 1,000 elements and 128 threads per block, eight blocks launch 1,024 threads. The bounds check keeps the extra 24 from accessing invalid memory.

A CUDA thread is a software execution context, not a dedicated CUDA core. Blocks are scheduled onto streaming multiprocessors, where threads are organized into warps of 32. CUDA's SIMT model lets us write per-thread code while the hardware issues instructions to groups of lanes. Different branch paths within a warp can leave some lanes inactive during parts of execution. [NVIDIA's kernel guide](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/writing-cuda-kernels.html) describes this execution model.

## Managing data between CPU and GPU

The CPU is the host; the GPU is the device. In the explicit-memory model I've studied, the host prepares inputs, allocates device buffers with `cudaMalloc`, copies data with `cudaMemcpy`, launches a kernel, retrieves results, and releases buffers with `cudaFree`. Keeping intermediate results on the device can avoid repeated transfers. This lifecycle is illustrated in [NVIDIA's CUDA C++ introduction](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/intro-to-cuda-cpp.html).

This means application performance includes allocation, transfers, and launches as well as computation. A fast kernel can still contribute little overall speedup when those other costs dominate.

## Choosing memory and coordinating access

Inside the GPU, memory has different scopes and purposes:

- **Registers** hold thread-private values in on-chip storage.
- **Shared memory** provides on-chip storage for cooperation within a block.
- **Global memory** holds device data accessible across blocks, with hardware caches helping some accesses.

“Local memory” also means thread-private, but it can reside in device memory; local does not automatically mean fast.

Shared memory is useful when threads reuse data. In tiled matrix multiplication, a block loads an input tile for each phase and reuses it for several calculations. Threads must coordinate: `__syncthreads()` provides a block barrier before consuming shared results or overwriting a tile still being read. It does not synchronize the whole grid. [NVIDIA's synchronization explanation](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/writing-cuda-kernels.html#thread-block-synchronization) covers this distinction.

## Understanding what limits performance

Memory access patterns matter. When neighboring warp lanes access adjacent addresses, **coalescing** can service their requests with fewer memory transactions. Scattered addresses can waste bandwidth. Tiling addresses a different issue by reducing repeated reads through reuse. [NVIDIA's memory guidance](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#coalesced-access-to-global-memory) explains coalescing.

Vector addition illustrates why arithmetic alone is insufficient. Each FP32 output nominally needs two four-byte reads and one four-byte write for one addition: 12 bytes per FLOP. Ignoring cache effects, that low arithmetic intensity makes memory bandwidth a central limit.

Occupancy measures resident warps relative to the maximum supported on a streaming multiprocessor. More ready warps can help hide latency, but registers and shared memory limit residency. More reuse can justify lower occupancy, so maximum occupancy is not automatically maximum performance. [NVIDIA's occupancy discussion](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#occupancy) makes this tradeoff explicit.

The main lesson I'm taking from these fundamentals is to reason about work and data together: choose which output each thread owns, make cooperation correct, and understand how values move through memory. Those decisions give performance measurements something concrete to explain.
