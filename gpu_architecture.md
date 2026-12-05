# GPU architecture and programming

CMPT 479/982

## Course overview

GPU architecture and programming studies the compute and memory principles of graphics processing units (GPUs) and how to use them effectively.

The course connects GPU compute and memory architecture with heterogeneous data-parallel programming in CUDA. It examines how threads, warps, scheduling, synchronization, and memory access influence program behavior and performance.

## Course topics

- Modern GPU architecture: threads, warps, synchronization, SIMD hardware, thread-block and warp scheduling, and control divergence.
- GPU memory hierarchy and architecture.
- GPU performance optimizations.
- Heterogeneous data-parallel computing using CUDA.
- CUDA programs and optimizations for convolution, reduction, sorting, and matrix multiplication.
- Extensions: graph operations, convolutional neural networks, and attention in large language models.

## Educational goals

- Understand the basics of GPU compute and memory architecture.
- Write GPU programs using CUDA.
- Read and analyze GPU architecture research.

## Note outline

- [Introduction and parallel programming](gpu_architecture_and_programming_cmpt_479/introduction_and_parallel_programming.md): parallel architectures and programming models, dependencies, CPU/GPU tradeoffs, Amdahl's law, host/device execution, CUDA indexing, and vector addition.
- [CUDA grids, GPU architecture, and scheduling](gpu_architecture_and_programming_cmpt_479/cuda_grids_gpu_architecture_and_scheduling.md): multidimensional mapping, image and matrix kernels, GPU hardware hierarchy, block synchronization, waves, warps, divergence, occupancy, and device queries.
- [GPU memory and performance](gpu_architecture_and_programming_cmpt_479/gpu_memory_and_performance.md): the roofline model, memory spaces, tiled matrix multiplication, shared-memory occupancy, coalescing, bank conflicts, vector accesses, coarsening, unrolling, and double buffering.

## Assignments and projects

- [CUDA GEMM thread mapping, memory coalescing, and block geometry](gpu_architecture_and_programming_cmpt_479/cuda_gemm_thread_mapping_and_coalescing.md): benchmarks of element-wise 2D, row-wise 1D, and column-wise 1D global-memory FP32 CUDA SGEMM kernels at $20{,}000 \times 20{,}000$ on an RTX 2000 Ada GPU, analyzing thread granularity, warp-level coalescing and broadcast, and block geometry.
- [Tiled, vectorized, and double-buffered CUDA GEMM](gpu_architecture_and_programming_cmpt_479/tiled_and_vectorized_cuda_gemm.md): four-stage FP32 CUDA GEMM optimization study ($20{,}000 \times 20{,}000$) progressing from naive global-memory multiplication to square shared-memory tiling, `float4` vectorized thread coarsening, and synchronous double buffering ($2.90\times$ kernel speedup, plus bank-conflict and occupancy analysis).
- [2D convolution in CUDA: constant memory, shared-memory tiling, and cached-halo tradeoffs](gpu_architecture_and_programming_cmpt_479/cuda_2d_convolution_tiling_and_caching.md): implementation and kernel-time analysis of four FP32 2D convolution CUDA kernels ($20{,}000 \times 20{,}000$ input, $5 \times 5$ filter) comparing global-memory, constant-memory broadcast, halo-loaded shared-memory tiling, and L1/L2 cached-halo tiling across $32 \times 32$, $16 \times 16$, and $8 \times 8$ block geometries.
- [GPU-accelerated 4-bit GPTQ quantization in CUDA](gpu_architecture_and_programming_cmpt_479/gptq_cuda_quantization.md): end-to-end 4-bit GPTQ post-training quantization for OPT models (125M–6.7B) with Tensor-Core Hessian accumulation, shared-memory and register-tiled CUDA quantization kernels (`v0`/`v1`), and cross-GPU profiling on RTX 2000 Ada and RTX 5070 Ti.

## Blog

- [What I'm learning about GPU computing with CUDA](gpu_architecture_and_programming_cmpt_479/cuda_fundamentals_blog.md): a short account of threads, warps, memory management, synchronization, and performance fundamentals.
