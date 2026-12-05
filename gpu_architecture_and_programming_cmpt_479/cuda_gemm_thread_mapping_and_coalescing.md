---
title: CUDA GEMM Thread Mapping, Memory Coalescing, and Block Geometry
course: CMPT 479/982
type: assignment
blog-ready-status: true
published: true
published_url: "https://tailuannguyen.com/posts/cuda-gemm-thread-mapping-and-coalescing.html"
published_date: 2026-12-05
slug: cuda-gemm-thread-mapping-and-coalescing
publish_target: blog
date: 2026-10-06
updated: 2026-12-04
tags:
  - cmpt479
  - cuda/gemm
  - gpu-memory
---

# CUDA GEMM Thread Mapping, Memory Coalescing, and Block Geometry

## Problem and Motivation

Dense single-precision matrix multiplication (SGEMM) is a foundational primitive in scientific computing and deep learning, and it is also one of the sharpest benchmarks for understanding how CUDA execution geometry interacts with GPU memory hardware. Given two square row-major matrices $M, N \in \mathbb{R}^{W \times W}$, the task is to compute $P = M N$ directly from global memory at large scale ($W = 20{,}000$, requiring $16\text{ TFLOPs}$ of arithmetic and $4.8\text{ GB}$ of device memory across $M$, $N$, and $P$).

Even before introducing software-managed shared-memory tiling (`__shared__`), two design decisions dramatically alter kernel throughput:

1. **Thread-to-output mapping (work granularity)**: assigning one thread per output element (2D grid), one thread per output row (1D grid), or one thread per output column (1D grid).
2. **Thread-block geometry**: selecting block dimensions $(D_x, D_y, 1)$ that govern warp-level memory coalescing, hardware broadcasts, SM occupancy, and grid dispatch overhead.

Although all three kernel designs perform the exact same $2W^3$ floating-point operations directly against global memory, benchmarking them on an NVIDIA RTX 2000 Ada GPU reveals a **$26.3\times$ performance spread**—from **534.75 s** down to **20.34 s**—driven entirely by how warps index row-major memory and how blocks occupy streaming multiprocessors (SMs).

---

## Mathematical and Architectural Foundations

### Row-Major Matrix Product and Nominal Traffic Model

For square matrices $M, N, P \in \mathbb{R}^{W \times W}$ stored in row-major order, element $(r, c)$ resides at linear index $r \cdot W + c$, and each output entry is the inner product of row $r$ of $M$ and column $c$ of $N$:

$$
P_{r,c} = \sum_{k=0}^{W-1} M_{r,k} \, N_{k,c}, \qquad 0 \le r, c < W.
$$

Counting one floating-point multiply and one add as 2 FLOPs, the total compute work is:

$$
\text{FLOPs} = 2W^3.
$$

At $W = 20{,}000$, this equals $2 \times (20{,}000)^3 = 1.6 \times 10^{13}\text{ FLOPs} = 16\text{ TFLOPs}$. Each FP32 matrix occupies $20{,}000^2 \times 4\text{ bytes} = 1.6 \times 10^9\text{ bytes} = 1.6\text{ GB}$ ($\approx 1.49\text{ GiB}$), so holding $M$, $N$, and $P$ simultaneously requires $4.8\text{ GB}$ ($\approx 4.47\text{ GiB}$) of device memory.

Following the roofline capacity-versus-traffic distinction in [[gpu_memory_and_performance]], we can contrast two **theoretical** traffic bounds (ignoring hardware caches):

- **Ideal reuse bound**: Reading each input element once and writing each output element once transfers $B_{\text{ideal}} = 12W^2\text{ bytes}$ ($4.8\text{ GB}$ at $W = 20{,}000$), giving an ideal arithmetic intensity of:

$$
I_{\text{ideal}} = \frac{2W^3}{12W^2} = \frac{W}{6} \approx 3{,}333\text{ FLOP/B}.
$$

- **Naive global-memory bound (no tiling, no cache)**: Computing each of the $W^2$ outputs directly from global memory issues $2W$ FP32 loads ($8W$ bytes) and one FP32 store ($4$ bytes), yielding nominal source-level traffic of $B_{\text{naive}} = W^2(8W + 4) \approx 8W^3\text{ bytes}$ ($64\text{ TB}$ at $W = 20{,}000$) and nominal arithmetic intensity:

$$
I_{\text{naive}} = \frac{2W^3}{W^2(8W + 4)} \approx 0.25\text{ FLOP/B}.
$$

At $0.25\text{ FLOP/B}$, every global-memory kernel sits deep in the memory-bandwidth-limited regime of the roofline; actual runtime depends heavily on how well warp access patterns avoid wasted DRAM transactions and how much implicit reuse is captured by L1/L2 caches.

### Warp Geometry, Coalescing, and Broadcast

Within a 2D CUDA thread block of shape $(D_x, D_y, 1)$, threads are linearized with `threadIdx.x` varying fastest:

$$
t_{\text{linear}} = \texttt{threadIdx.y} \cdot D_x + \texttt{threadIdx.x}.
$$

Hardware executes threads in 32-lane **warps** of consecutive $t_{\text{linear}}$ values (see [[cuda_grids_gpu_architecture_and_scheduling]]). Global memory transactions are serviced in 32-byte sectors (up to 128-byte cache lines):

- **Coalesced unit-stride access**: When consecutive lanes in a warp index consecutive FP32 elements (`stride = 1`), all 32 lanes (128 bytes) are satisfied by a single 128-byte aligned cache-line fetch (four 32-byte sectors).
- **Hardware broadcast**: When all 32 lanes read the exact same memory address (zero stride across lanes), the memory subsystem fetches one 32-byte sector and broadcasts that 4-byte scalar to every lane in the warp.
- **Uncoalesced strided access**: When adjacent lanes read addresses separated by $W$ floats ($20{,}000 \times 4 = 80{,}000\text{ bytes} = 625$ cache lines apart), each lane touches a distinct 32-byte sector, wasting up to $7/8$ of every fetched sector (and $31/32$ of a 128-byte cache line) unless subsequent loop iterations hit the remaining elements before eviction.
- **Partial warps**: When a 1D block contains fewer than 32 threads—such as `(16, 1, 1)` or `(8, 1, 1)`—the hardware still allocates one full 32-lane warp per block, leaving 16 or 24 SIMD lanes permanently inactive.

### Theoretical SM Occupancy on Ada Lovelace (Compute Capability 8.9)

On an NVIDIA RTX 2000 Ada GPU (Compute Capability 8.9, ~16 GB VRAM), per-SM residency limits are:

- **Maximum resident threads per SM**: $1{,}536$ ($48$ warps)
- **Maximum resident blocks per SM**: $24$
- **Register file per SM**: $65{,}536$ 32-bit registers (allocated at 256-register granularity per warp)

Theoretical occupancy is the ratio of resident active warps (or threads) to the SM ceiling:

$$
\text{Occupancy} = \frac{\text{Active Warps per SM}}{48} = \frac{\text{Active Threads per SM}}{1{,}536}.
$$

For the element-wise 2D kernel (recorded at 40 registers/thread), each warp consumes $40 \times 32 = 1{,}280$ registers (an exact multiple of 256), so all 48 warps require $48 \times 1{,}280 = 61{,}440 \le 65{,}536$ registers. Thus, registers do not constrain occupancy below the thread-count or block-count limits for these configurations.

---

## Implementation Details

### Build Configuration, Host Harness, and Verification

All three kernels share an identical host driver and build setup. Each `.cpp` source is compiled as CUDA C++ via `nvcc` targeting the host GPU natively:

```makefile
NVCC = nvcc
NVCCFLAGS = -arch=native -x cu
# Compiled per configuration with -DOPTION=0|1|2(|3)
```

In `main()`, host buffers `M`, `N`, and `P` are allocated with `malloc`, initialized identically by row parity, passed to `matrixMul()`, and freed after printing the top-left $2 \times 2$ entries of `P`:

```cpp
int Width = 20000;
for (int i = 0; i < Width * Width; i++) {
    int row = i / Width;
    if (row % 2 == 0) {
        M[i] = 0.005f;
        N[i] = 0.005f;
    } else {
        M[i] = 0.004f;
        N[i] = 0.004f;
    }
}
```

Because $N_{k,c} = 0.005$ for the $10{,}000$ even indices $k$ and $0.004$ for the $10{,}000$ odd indices $k$, the exact real-valued product is independent of column $c$:

- **Even rows** ($M_{r,k} = 0.005$):

$$
P_{r,c} = 10{,}000 \cdot (0.005 \times 0.005 + 0.005 \times 0.004) = 10{,}000 \times 0.000045 = 0.45.
$$

- **Odd rows** ($M_{r,k} = 0.004$):

$$
P_{r,c} = 10{,}000 \cdot (0.004 \times 0.005 + 0.004 \times 0.004) = 10{,}000 \times 0.000036 = 0.36.
$$

The programs print `0.450004 0.450004` on row 0 and `0.359998 0.359998` on row 1—matching the exact values to within $\sim 10^{-5}$ relative FP32 rounding drift accumulated over $20{,}000$ sequential additions of binary-inexact decimal constants (`0.005f`, `0.004f`).

### Measurement Scope

Inside `matrixMul()`, device allocation (`cudaMalloc`), host-to-device copies (`cudaMemcpyHostToDevice`), and device-to-host copies (`cudaMemcpyDeviceToHost`) all occur **outside** the CUDA event timer:

```cpp
cudaEvent_t start, stop;
cudaEventCreate(&start);
cudaEventCreate(&stop);

cudaEventRecord(start);
matrixMulKernel<<<dimGrid, dimBlock>>>(M_d, N_d, P_d, Width);
cudaEventRecord(stop);

cudaEventSynchronize(stop);

float milliseconds = 0;
cudaEventElapsedTime(&milliseconds, start, stop);
```

Consequently, every reported runtime measures **kernel-only GPU execution time** in seconds (`milliseconds / 1000.0f`), excluding allocation and PCIe transfer overhead ($3.2\text{ GB}$ H2D + $1.6\text{ GB}$ D2H). Each executable runs the kernel once without a warmup launch or multi-run averaging.

### Three Thread-Mapping Strategies

Grid dimensions use integer ceiling division so arbitrary matrix widths are covered safely:

$$
G_x = \left\lceil \frac{W}{D_x} \right\rceil = \left\lfloor \frac{W + D_x - 1}{D_x} \right\rfloor, \qquad G_y = \left\lceil \frac{W}{D_y} \right\rceil = \left\lfloor \frac{W + D_y - 1}{D_y} \right\rfloor.
$$

At $W = 20{,}000$, all tested block dimensions ($8$, $16$, $32$) divide $W$ evenly, so no launched thread falls outside the matrix boundary in these experiments, though bounds checks remain essential for general dimensions.

#### 1. Element-Wise 2D Thread Mapping (1 Thread per Output Element)

A 2D grid launches $W^2 = 4 \times 10^8$ threads across four compile-time block shapes: `(32, 32, 1)`, `(16, 16, 1)`, `(32, 16, 1)`, and `(8, 8, 1)`. Each thread owns a single `(Row, Col)` coordinate and accumulates one length-$W$ dot product in a private register `Pvalue`:

```cpp
__global__ void matrixMulKernel(float* M, float* N, float* P, int Width) {
    int Row = blockIdx.y * blockDim.y + threadIdx.y;
    int Col = blockIdx.x * blockDim.x + threadIdx.x;

    if (Row < Width && Col < Width) {
        float Pvalue = 0;
        for (int k = 0; k < Width; ++k) {
            Pvalue += M[Row * Width + k] * N[k * Width + Col];
        }
        P[Row * Width + Col] = Pvalue;
    }
}
```

When $D_x = 32$, all 32 lanes of a warp share the same `Row` and sweep 32 consecutive columns `Col..Col+31`, achieving full 128-byte coalescing on `N` and `P` and a 32-way broadcast on `M`. When $D_x < 32$, each warp wraps across $32 / D_x$ consecutive rows.

#### 2. Row-Wise 1D Thread Mapping (1 Thread per Output Row)

A 1D grid launches only $W = 20{,}000$ threads across block shapes `(32, 1, 1)`, `(16, 1, 1)`, and `(8, 1, 1)`. Each thread owns an entire output row and loops sequentially over all $W$ columns:

```cpp
__global__ void matrixMulKernel(float* M, float* N, float* P, int Width) {
    int Row = blockIdx.x * blockDim.x + threadIdx.x;
    if (Row < Width) {
        for (int Col = 0; Col < Width; ++Col) {
            float Pvalue = 0;
            for (int k = 0; k < Width; ++k) {
                Pvalue += M[Row * Width + k] * N[k * Width + Col];
            }
            P[Row * Width + Col] = Pvalue;
        }
    }
}
```

Because `threadIdx.x` maps to `Row`, adjacent warp lanes access `M[Row * Width + k]` and `P[Row * Width + Col]` at stride $W$ ($80\text{ KB}$ apart), while `N[k * Width + Col]` is uniform across the warp (broadcast).

#### 3. Column-Wise 1D Thread Mapping (1 Thread per Output Column)

Using the same 1D launch geometry ($W = 20{,}000$ threads total), each thread instead owns an entire output column and loops sequentially over all $W$ rows:

```cpp
__global__ void matrixMulKernel(float* M, float* N, float* P, int Width) {
    int Col = blockIdx.x * blockDim.x + threadIdx.x;
    if (Col < Width) {
        for (int Row = 0; Row < Width; ++Row) {
            float Pvalue = 0;
            for (int k = 0; k < Width; ++k) {
                Pvalue += M[Row * Width + k] * N[k * Width + Col];
            }
            P[Row * Width + Col] = Pvalue;
        }
    }
}
```

Mapping `threadIdx.x` to `Col` flips the memory access pattern: adjacent lanes now access `N[k * Width + Col]` and `P[Row * Width + Col]` at unit stride (coalesced), while `M[Row * Width + k]` is uniform across the warp (broadcast).

#### Warp Access-Pattern Summary (at $D_x = 32$)

| Mapping Strategy | Total Threads | `M[Row * W + k]` Across Warp | `N[k * W + Col]` Across Warp | `P[Row * W + Col]` Across Warp |
| :--- | :---: | :--- | :--- | :--- |
| **Element-wise 2D** | $W^2 = 4 \times 10^8$ | Same address (**Broadcast**) | Unit stride (**Coalesced**) | Unit stride (**Coalesced**) |
| **Row-wise 1D** | $W = 20{,}000$ | Stride $W$ (**Uncoalesced**) | Same address (**Broadcast**) | Stride $W$ (**Uncoalesced**) |
| **Column-wise 1D** | $W = 20{,}000$ | Same address (**Broadcast**) | Unit stride (**Coalesced**) | Unit stride (**Coalesced**) |

---

## Experimental Results and Analysis

All measurements were collected on an **NVIDIA RTX 2000 Ada Generation** (Compute Capability 8.9, ~16 GB VRAM) for $20{,}000 \times 20{,}000$ FP32 matrices ($16\text{ TFLOPs}$), reporting kernel-only CUDA event time. Effective throughput is computed as $\text{TFLOP/s} = 16 / t_{\text{kernel}}$.

### Element-Wise 2D Block Geometry Sweep

| Block $(D_x, D_y, 1)$ | Threads / Block | Warps / Block | Grid $(G_x, G_y, 1)$ | Total Blocks | Max Active Blocks / SM | Active Threads / SM | Theoretical Occupancy | Kernel Time (s) | Achieved (TFLOP/s) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| $(32, 32, 1)$ | 1,024 | 32 | $(625, 625, 1)$ | 390,625 | 1 | 1,024 / 1,536 | 66.67% | 21.4515 | 0.746 |
| $(16, 16, 1)$ | 256 | 8 | $(1250, 1250, 1)$ | 1,562,500 | 6 | 1,536 / 1,536 | 100.0% | 21.6117 | 0.740 |
| **$(32, 16, 1)$** | **512** | **16** | **$(625, 1250, 1)$** | **781,250** | **3** | **1,536 / 1,536** | **100.0%** | **20.3360** | **0.787** |
| $(8, 8, 1)$ | 64 | 2 | $(2500, 2500, 1)$ | 6,250,000 | 24 | 1,536 / 1,536 | 100.0% | 60.7379 | 0.263 |

### Row-Wise vs. Column-Wise 1D Mapping Comparison

Each 1D configuration has at most 1 warp per block (partial warp when $D_x < 32$), so the 24-blocks/SM hardware limit caps residency at 24 warps/SM (50% warp occupancy), with active non-predicated threads per SM scaling down proportionally to $D_x$.

| Block $(D_x, 1, 1)$ | Grid $(G_x, 1, 1)$ | Total Blocks | Active Threads / SM (24 blocks/SM cap) | Row-Wise Time (s) | Row-Wise (TFLOP/s) | Column-Wise Time (s) | Column-Wise (TFLOP/s) | Col vs. Row Speedup |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| $(32, 1, 1)$ | $(625, 1, 1)$ | 625 | 768 (100% lanes active) | 534.7500 | 0.030 | **156.351** | **0.102** | **3.42$\times$** |
| $(16, 1, 1)$ | $(1250, 1, 1)$ | 1,250 | 384 (50% lanes active) | 486.8300 | 0.033 | 241.590 | 0.066 | 2.02$\times$ |
| $(8, 1, 1)$ | $(2500, 1, 1)$ | 2,500 | 192 (25% lanes active) | **443.4050** | **0.036** | 453.502 | 0.035 | 0.98$\times$ |

### Why Element-Wise 2D Outperforms Both 1D Mappings by 7.7$\times$–26.3$\times$

The fastest element-wise configuration—`(32, 16, 1)` at **20.3360 s**—outperforms the best column-wise run (`(32, 1, 1)` at **156.351 s**) by **$7.69\times$**, the best row-wise run (`(8, 1, 1)` at **443.405 s**) by **$21.80\times$**, and the worst row-wise run (`(32, 1, 1)` at **534.750 s**) by **$26.30\times$**.

Two architectural effects explain why element-wise 2D beats column-wise 1D by $7.69\times$ even though both have coalesced `N`/`P` accesses and broadcast `M` reads:

1. **Occupancy and latency hiding**: Element-wise 2D deploys $4 \times 10^8$ threads ($781{,}250$ blocks at `(32, 16, 1)`), sustaining 48 active warps/SM (100% occupancy) to hide global-memory latency. Column-wise 1D launches only $20{,}000$ threads in 1-warp blocks (`625` blocks at `(32, 1, 1)`), hitting the 24-blocks/SM ceiling at 24 warps/SM (50% warp occupancy).
2. **Intra-block L1 cache reuse of $N$ vs. streaming eviction**: Although both kernels issue the same $W^3$ nominal loop-level loads of $N$, their temporal locality differs sharply. In a `(32, 16, 1)` element-wise block, 16 warps process 16 consecutive rows over the **exact same** 32 columns of $N$ concurrently on the same SM, so a 128-byte cache line of `N[k * W + Col..Col+31]` brought into L1 by one warp is reused by the other 15 warps in the block. In column-wise 1D, each block has only one warp iterating over `Row = 0..19,999`, streaming $20{,}000 \times 128\text{ bytes} = 2.56\text{ MB}$ of $N$ per outer `Row` iteration—far larger than an SM's L1 cache—so `N` is evicted before the next `Row` begins and must be re-fetched from lower memory levels.

### Why Column-Wise Beats Row-Wise at Width 32—and Why Their Block-Size Trends Invert

At `(32, 1, 1)`, column-wise (**156.351 s**) is **$3.42\times$ faster** than row-wise (**534.750 s**) directly because of coalescing: column-wise reads `N` and writes `P` at unit stride (full 128-byte transactions) while broadcasting `M`, whereas row-wise incurs $80\text{ KB}$-strided uncoalesced accesses on `M` and `P` across all 32 warp lanes.

However, shrinking the 1D block size from 32 to 16 to 8 pushes the two kernels in **opposite directions**, until row-wise slightly edges out column-wise at `(8, 1, 1)` (443.41 s vs. 453.50 s):

- **Column-wise degrades sharply ($156.35\text{ s} \to 241.59\text{ s} \to 453.50\text{ s}$, a $2.90\times$ slowdown)**: Because CUDA allocates a full 32-lane warp per block regardless of block size, `(16, 1, 1)` leaves 50% of warp lanes idle and `(8, 1, 1)` leaves 75% idle. Under the 24-blocks/SM limit, active useful threads per SM fall from $768 \to 384 \to 192$, while each warp's `N` coalescing width and `M` broadcast fan-out shrink by $2\times$ and $4\times$.
- **Row-wise improves modestly ($534.75\text{ s} \to 486.83\text{ s} \to 443.41\text{ s}$, a $1.21\times$ speedup)**: Each thread in the row-wise kernel sweeps `k = 0..19,999` sequentially along its own row of `M`, so once a 128-byte cache line of `M` is fetched, the next 31 iterations of `k` reuse that same line *if* it survives in L1. At `(32, 1, 1)`, 24 resident blocks/SM mean 768 threads stream 768 distinct rows simultaneously (requiring $768 \times 128\text{ B} = 96\text{ KB}$ of active L1 lines just for the current `k`, alongside `N`), inducing severe per-warp uncoalesced transaction serialization and likely L1 cache thrashing. At `(8, 1, 1)`, active threads/SM drop to 192 ($24\text{ KB}$ of active `M` lines), reducing per-warp sector replays (8 sectors instead of 32 per load instruction) and providing finer grid distribution (2,500 blocks vs. 625 blocks). *(Note: L1 cache-hit counters were not profiled in this experiment, so this cache-pressure explanation is an architectural interpretation of the observed trend rather than a directly measured counter.)*

### Why Block Geometry Matters Inside the Element-Wise 2D Kernel

Within the 2D kernel, block shape alone creates a **$2.99\times$ gap** between the best and worst configurations:

1. **Optimal balance at `(32, 16, 1)` (20.3360 s)**: Setting $D_x = 32$ aligns every 32-lane warp cleanly to a single row—yielding full 128-byte coalesced reads of `N`, single-row 32-way broadcasts of `M`, and coalesced writes to `P`. Meanwhile, 512 threads/block (16 warps) divides the 1,536-thread SM limit cleanly into 3 resident blocks/SM (**100% theoretical occupancy**) while keeping the grid manageable ($781{,}250$ blocks).
2. **Comparable speed at `(32, 32, 1)` (21.4515 s) and `(16, 16, 1)` (21.6117 s)**:
   - `(32, 32, 1)` is only $1.055\times$ slower ($5.49\%$ longer runtime; equivalently, `(32, 16, 1)` gives a $5.20\%$ time reduction). It preserves the same ideal $D_x = 32$ warp access pattern, and although 1,024 threads/block caps residency at 1 block/SM (**66.67% occupancy**, 32 warps/SM), 32 active warps/SM are nearly sufficient to saturate global memory throughput for this kernel.
   - `(16, 16, 1)` is $1.063\times$ slower ($6.27\%$ longer runtime; equivalently, `(32, 16, 1)` gives a $5.90\%$ time reduction). It achieves **100% occupancy** (6 blocks/SM), and although $D_x = 16$ causes each warp to span **2 consecutive rows** (`threadIdx.y` pairs), both half-warps still access the *same* 16 contiguous columns of `N` (one 64-byte segment / two 32-byte sectors shared across both rows), while `M` splits from a 32-way broadcast into two 16-way broadcasts (2 sector requests per warp per `k` step) and `P` writes split across 2 rows.
3. **Severe collapse at `(8, 8, 1)` (60.7379 s — $2.99\times$ slower despite 100% occupancy)**:
   - **4-row warp splitting**: With $D_x = 8$, linear thread IDs 0..31 span 4 consecutive rows (`threadIdx.y = 0..3`), 8 columns each. Every quarter-warp still requests the *same* 8 aligned columns of `N[k * W + bx*8 + (0..7)]` (a single 32-byte aligned sector—not four separate sectors for `N`), **but** `M[Row * W + k]` fragments into **4 distinct addresses separated by $80\text{ KB}$** per warp per `k` iteration, quadrupling warp-level `M` sector transactions across the grid (and similarly splitting final `P` stores into four 32-byte sectors).
   - **Loss of intra-block reuse and block dispatch overhead**: Only 8 rows (2 warps) share each 8-column strip of `N` per block (down from 16 rows / 16 warps in `(32, 16, 1)`), and the grid explodes to **$6{,}250{,}000$ blocks** ($8\times$ more than `(32, 16, 1)` and $16\times$ more than `(32, 32, 1)`), adding substantial hardware block-scheduling overhead.

---

## Takeaways and Failure Modes

- **Theoretical occupancy does not guarantee speed**: `(8, 8, 1)` hits **100% theoretical occupancy** (24 blocks/SM, 48 warps/SM) yet runs **$2.83\times$ slower** than `(32, 32, 1)` at **66.67% occupancy** (1 block/SM, 32 warps/SM). Warp-level memory transaction efficiency and block scheduling dominate once enough warps are active to hide latency.
- **Align `blockDim.x` to warp width for row-major layouts**: Mapping `threadIdx.x` to the fastest-varying matrix dimension (`Col`) with $D_x = 32$ ensures full 128-byte coalescing on `N` and `P` and avoids splitting `M` broadcasts across multiple rows.
- **Never size blocks smaller than one warp (32 threads)**: Launching 16- or 8-thread blocks permanently idles 50%–75% of hardware SIMD lanes while burning per-SM block slots.
- **Why global-memory SGEMM hits a hard ceiling**: Even the best configuration (`(32, 16, 1)`) achieves only **$0.787\text{ TFLOP/s}$**—a small fraction of an Ada Lovelace GPU's FP32 compute capacity. Without explicit `__shared__` memory tiling, nominal arithmetic intensity remains stuck at $0.25\text{ FLOP/B}$, relying exclusively on incidental L1/L2 cache reuse rather than guaranteed $O(B)$-fold tile reuse. Shared-memory tiling, thread coarsening (register blocking), and vectorized loads are the direct next optimizations.
- **Implementation and benchmarking caveats to harden in production code**:
  - *32-bit byte-count overflow risk*: All three host routines compute `int size = Width * Width * sizeof(float);`. At $W = 20{,}000$, `size = 1,600,000,000` fits within signed 32-bit `int` ($2{,}147{,}483{,}647$), but overflows silently for $W \ge 23{,}171$. Byte sizes and linear offsets should use `size_t`.
  - *Minimal output validation*: Checking only `P[0..1, 0..1]` verifies basic arithmetic on rows 0 and 1, but would miss off-by-one boundary bugs near `Row = Width - 1` or `Col = Width - 1`.
  - *Error checking and warmup*: Production benchmarks should wrap CUDA API calls and launches with error checks (`cudaGetLastError()`), run a warmup launch, average across multiple iterations, and separately report PCIe H2D/D2H transfer costs when evaluating end-to-end runtime.
