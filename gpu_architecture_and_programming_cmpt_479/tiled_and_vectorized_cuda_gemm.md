---
title: Tiled, Vectorized, and Double-Buffered CUDA GEMM
course: CMPT 479/982
type: assignment
blog-ready-status: true
published: true
published_url: "https://tailuannguyen.com/posts/tiled-and-vectorized-cuda-gemm.html"
published_date: 2026-12-05
slug: tiled-and-vectorized-cuda-gemm
publish_target: blog
date: 2026-10-06
updated: 2026-12-04
tags:
  - cmpt479
  - cuda/gemm
  - shared-memory
---

# Tiled, Vectorized, and Double-Buffered CUDA GEMM

Dense matrix multiplication (GEMM) is the canonical benchmark for understanding the GPU memory hierarchy because its arithmetic work scales as $O(W^3)$ while its data footprint scales as $O(W^2)$. A naive CUDA implementation fails to exploit that reuse: every thread streams an entire row and column from global device memory, leaving floating-point units starved behind off-chip memory traffic.

This note documents a four-stage progression of single-precision (FP32) square GEMM kernels ($P = M N$ at $W = 20{,}000$, representing $16\text{ TFLOPs}$ of arithmetic over three $1.6\text{ GB}$ matrices):

1. **Naive global-memory GEMM** (one thread per output element, no shared memory)
2. **Square shared-memory tiled GEMM** (tile dimensions equal to block dimensions)
3. **Vectorized `float4` thread-coarsened tiled GEMM** (tile dimensions larger than block dimensions; four outputs per thread)
4. **Double-buffered vectorized tiled GEMM** (two alternating shared-memory buffers to halve per-phase barrier synchronizations)

Across these four stages on $20{,}000 \times 20{,}000$ FP32 matrices, kernel-only execution time drops from **$21.3736\text{ s}$** ($0.749\text{ TFLOP/s}$, $32 \times 32$ naive baseline) to **$7.37805\text{ s}$** ($2.169\text{ TFLOP/s}$)—a **$2.90\times$ speedup** ($65.48\%$ time reduction)—while revealing why undersized tiles regress by up to $29.8\times$, why `float4` coarsening delivers the largest single jump, and why synchronous alternating-buffer double buffering only modestly improves over single-buffered coarsening.

---

## Mathematical and Architectural Foundations

### Problem Definition and Roofline Context

Given two row-major FP32 matrices $M, N \in \mathbb{R}^{W \times W}$, dense matrix multiplication computes $P \in \mathbb{R}^{W \times W}$ with entries

$$
P_{r,c} = \sum_{k=0}^{W-1} M_{r,k} N_{k,c}, \qquad 0 \le r, c < W.
$$

Counting one multiply and one add per inner-product term as $2$ FLOPs, total arithmetic work is $2W^3$. At $W = 20{,}000$:

- **Total arithmetic:** $2 \times (20{,}000)^3 = 1.6 \times 10^{13}\text{ FLOPs} = 16\text{ TFLOPs}$.
- **Memory footprint:** each FP32 matrix occupies $20{,}000^2 \times 4 = 1.6 \times 10^9\text{ bytes}$ ($1.6\text{ GB}$, or $1.49\text{ GiB}$), so $M$, $N$, and $P$ together occupy $4.8\text{ GB}$ in device memory.

Following the roofline analysis in [[gpu_memory_and_performance]], if each input element were read once and each output written once ($12W^2$ bytes total), ideal arithmetic intensity would be

$$
I_{\text{ideal}} = \frac{2W^3}{12W^2} = \frac{W}{6} \approx 3{,}333.3\text{ FLOP/B} \quad (W = 20{,}000).
$$

In contrast, a naive kernel where each thread independently computes one $P_{r,c}$ issues $2W$ FP32 global loads and $1$ FP32 global store per output element. Ignoring L1/L2 cache filtering, nominal global traffic is $4W^2(2W + 1) \approx 8W^3$ bytes ($64\text{ TB}$ of reads at $W = 20{,}000$), giving an uncached arithmetic intensity of

$$
I_{\text{naive}} = \frac{2W^3}{4W^2(2W + 1)} \approx 0.25\text{ FLOP/B}.
$$

Even with hardware caching absorbing part of the row/column reuse, the naive kernel stays deep in the memory-bandwidth-limited regime.

### Blocked (Tiled) GEMM Formulation

Partition $M$, $N$, and $P$ into $T \times T$ submatrices (tiles), with $B = \lceil W / T \rceil$ tiles along each dimension. Denote the $(i, j)$ tile of a matrix by $X^{(i,j)} \in \mathbb{R}^{T \times T}$. Each output tile $P^{(i,j)}$ is the sum of $B$ tile products across phases $\text{ph} = 0, \dots, B - 1$:

$$
P^{(i,j)} = \sum_{\text{ph}=0}^{B-1} M^{(i,\text{ph})} \, N^{(\text{ph},j)}.
$$

Assigning one thread block to each output tile $P^{(i,j)}$ lets the block cooperatively load $M^{(i,\text{ph})}$ and $N^{(\text{ph},j)}$ once from global memory into on-chip shared memory, synchronize, and reuse every loaded element $T$ times during the inner multiply-accumulate loop.

Assuming $T \mid W$ (which holds for $W = 20{,}000 = 2^5 \cdot 5^4$ and every tested $T \in \{2, 4, 8, 16, 32\}$), there are $(W/T)^2$ blocks, each running $W/T$ phases and loading $2 \cdot 4T^2$ bytes per phase:

$$
\text{Bytes}_{\text{read}}(T) = \left(\frac{W}{T}\right)^2 \cdot \left(\frac{W}{T}\right) \cdot 8T^2 = \frac{8W^3}{T}.
$$

Global read traffic drops by a factor of $T$ (at $T = 32$ and $W = 20{,}000$, nominal reads fall from $64\text{ TB}$ to $2\text{ TB}$), and nominal arithmetic intensity rises linearly with $T$:

$$
I_{\text{tiled}}(T) = \frac{2W^3}{\frac{8W^3}{T} + 4W^2} \approx \frac{T}{4}\text{ FLOP/B}.
$$

| Tile Width $T$ | Global Read Reduction | Nominal Intensity $T/4$ (FLOP/B) | Single-Buffered Shared Mem ($8T^2$) | Double-Buffered Shared Mem ($16T^2$) |
| :---: | :---: | :---: | :---: | :---: |
| $2$ | $2\times$ | $0.50$ | $32\text{ B}$ | — |
| $4$ | $4\times$ | $1.00$ | $128\text{ B}$ | $256\text{ B}$ |
| $8$ | $8\times$ | $2.00$ | $512\text{ B}$ | $1{,}024\text{ B}$ ($1\text{ KiB}$) |
| $16$ | $16\times$ | $4.00$ | $2{,}048\text{ B}$ ($2\text{ KiB}$) | $4{,}096\text{ B}$ ($4\text{ KiB}$) |
| $32$ | $32\times$ | $8.00$ | $8{,}192\text{ B}$ ($8\text{ KiB}$) | $16{,}384\text{ B}$ ($16\text{ KiB}$) |

### Vectorized `float4` Access and Thread Coarsening

Raising $T$ alone only cuts *global* memory traffic. In standard one-element-per-thread tiling, every multiply-accumulate (2 FLOPs) still executes two 4-byte shared-memory loads (`Mds[ty][k]` and `Nds[k][tx]`), yielding just $2 / 8 = 0.25\text{ FLOP/B}$ from shared memory, while large $32 \times 32$ tiles force $1{,}024$-thread blocks that can limit streaming multiprocessor (SM) residency (see [[cuda_grids_gpu_architecture_and_scheduling]]).

Decoupling tile size from block size via $1 \times 4$ thread coarsening (`dimBlock = (T/4, T, 1)` covering a $T \times T$ output tile) attacks all three bottlenecks at once:

1. **128-bit memory transactions:** loading and storing `float4` (16 bytes) issues wide `LDG.128`/`STG.128` global instructions and `LDS.128`/`STS.128` shared-memory instructions instead of four separate 32-bit instructions.
2. **Register reuse of $M$ tile values:** in each outer step $k \in \{0, \dots, T/4 - 1\}$, a thread loads one `float4` from `Mds` ($16\text{ B}$) and four `float4` rows from `Nds` ($64\text{ B}$), reusing each scalar of the `Mds` vector across all four output lanes (`Pvalue.x`, `.y`, `.z`, `.w`). That performs $4 \times 4 = 16$ FMAs ($32\text{ FLOPs}$) per $80\text{ B}$ of shared-memory reads—raising shared-memory arithmetic intensity from $0.25$ to $0.40\text{ FLOP/B}$ and cutting `Mds` shared reads by $4\times$.
3. **Fewer threads per block at equal tile reuse:** a $32 \times 32$ tile now requires $256$ threads ($8$ warps) rather than $1{,}024$ threads ($32$ warps), maintaining the same $32\times$ global-memory reduction while giving the SM scheduler finer block granularity.

### Double-Buffering Synchronization Trade-Off

In single-buffered tiling, each phase requires **two** block barriers (`__syncthreads()`):

1. After loading `Mds` and `Nds`, before reading them (prevents read-after-write hazards).
2. After the multiply-accumulate loop, before the next phase overwrites `Mds` and `Nds` (prevents write-after-read hazards).

Allocating two alternating shared-memory buffers (`Mds[2]`, `Nds[2]`, indexed by `buffer = ph % 2`) removes the second barrier. Fast warps finishing phase `ph` can immediately advance to phase `ph + 1` and write into `1 - buffer` while slower warps still read from `buffer`. Before any warp can reuse `buffer` in phase `ph + 2`, all warps must pass the single `__syncthreads()` in phase `ph + 1`, guaranteeing that every phase-`ph` read from `buffer` has completed.

Crucially, this synchronous alternating-buffer design trades **double the shared memory per block** ($16T^2$ bytes instead of $8T^2$) for **half as many block barriers** (from $2W/T$ down to $W/T$) plus limited inter-warp skewing. Unlike true asynchronous hardware pipelining (`cp.async` / `cuda::memcpy_async`) or explicit intra-thread prefetching into registers, each thread still executes a synchronous load for phase `ph` and blocks at `__syncthreads()` before computing phase `ph`.

### Shared-Memory Bank Conflicts

CUDA shared memory is organized into $32$ banks of 4-byte (32-bit) width: a 4-byte word at flat float index $w$ resides in bank $w \bmod 32$. Within a 32-thread warp:

- Threads accessing distinct banks execute without conflict.
- Threads accessing the **exact same 4-byte address** are served via hardware broadcast without conflict.
- Threads accessing **different addresses that map to the same bank** serialize into an $n$-way bank conflict.

This distinction becomes critical when `blockDim.x < 32`, because a single 32-thread warp spans multiple rows of a 2D shared-memory tile.

---

## Implementation Details

### Experimental Harness, Verification, and Build Flags

All four kernels share an identical host harness and build setup:

- **Compilation:** `nvcc -arch=native -x cu -DOPTION=<opt> <source> -o <binary>`, treating the `.cpp` sources as CUDA C++ and targeting the local GPU architecture natively.
- **Matrix initialization:** Both $M$ and $N$ are $20{,}000 \times 20{,}000$ FP32 row-major arrays with uniform rows: `0.005f` on even rows ($r \equiv 0 \pmod 2$) and `0.004f` on odd rows ($r \equiv 1 \pmod 2$). Every column of $N$ therefore sums to $10{,}000 \times (0.005 + 0.004) = 90$, giving exact analytical outputs $P_{r,c} = 0.005 \times 90 = 0.45$ for even rows and $P_{r,c} = 0.004 \times 90 = 0.36$ for odd rows.
- **Validation:** Every binary prints eight corner entries—$(0,0)$, $(0,1)$, $(1,0)$, $(1,1)$, $(19999,19999)$, $(19999,19998)$, $(19998,19999)$, and $(19998,19998)$. The vectorized and double-buffered variants additionally assert $|P_{r,c} - P^{\text{expected}}_{r,c}| < 10^{-4}$ and exit nonzero on mismatch.
- **Timing scope:** Kernel time is measured with CUDA events (`cudaEventRecord(start)` immediately before kernel launch, `cudaEventRecord(stop)` immediately after, synchronized via `cudaEventSynchronize(stop)`, and reported as `milliseconds / 1000.0f`). Host allocation, input initialization, `cudaMalloc`, host-to-device and device-to-host `cudaMemcpy`, validation, and `cudaFree` are **excluded**. Each run executes a single timed launch with no warmup pass or multi-run averaging.
- **32-bit size caveat:** The host wrapper computes `int size = width * width * sizeof(float);`. At $W = 20{,}000$, `size = 1,600,000,000`, which fits in a signed 32-bit `int` ($< 2{,}147{,}483{,}647$), but scaling beyond $W = 23{,}170$ would overflow `int` and requires `size_t`.

### Variant 1: Naive Global-Memory GEMM

Each thread maps directly to one output coordinate `(row, col)` using standard 2D grid-block indexing and accumulates the full dot product directly from global arrays `M` and `N`:

```cpp
__global__ void matrixMulKernel(float* M, float* N, float* P, int width) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < width && col < width) {
        float Pvalue = 0;
        for (int k = 0; k < width; ++k) {
            Pvalue += M[row * width + k] * N[k * width + col];
        }
        P[row * width + col] = Pvalue;
    }
}
```

Four 2D block shapes are evaluated: `(8, 8, 1)`, `(16, 16, 1)`, `(32, 16, 1)`, and `(32, 32, 1)`, with grid dimensions `ceil(width / DIM_X)` by `ceil(width / DIM_Y)`.

### Variant 2: Square Shared-Memory Tiled GEMM

Each block has `dimBlock(TILE_WIDTH, TILE_WIDTH, 1)` and declares two square tiles `Mds[TILE_WIDTH][TILE_WIDTH]` and `Nds[TILE_WIDTH][TILE_WIDTH]` in shared memory. Over `ceil(Width / TILE_WIDTH)` phases, each thread loads one element of `M` and one element of `N` (zero-padding out-of-bounds positions so partial boundary tiles remain valid without branching inside the inner loop), synchronizes, accumulates `TILE_WIDTH` products from shared memory, and synchronizes again before the next phase overwrites the tiles:

```cpp
__global__ void matrixMulKernel(float* M, float* N, float* P, int Width) {
    __shared__ float Mds[TILE_WIDTH][TILE_WIDTH];
    __shared__ float Nds[TILE_WIDTH][TILE_WIDTH];

    int Row = blockIdx.y * TILE_WIDTH + threadIdx.y;
    int Col = blockIdx.x * TILE_WIDTH + threadIdx.x;
    float Pvalue = 0;

    for (int ph = 0; ph < (Width + TILE_WIDTH - 1) / TILE_WIDTH; ++ph) {
        if (Row < Width && ph * TILE_WIDTH + threadIdx.x < Width)
            Mds[threadIdx.y][threadIdx.x] = M[Row * Width + ph * TILE_WIDTH + threadIdx.x];
        else
            Mds[threadIdx.y][threadIdx.x] = 0.0f;

        if (ph * TILE_WIDTH + threadIdx.y < Width && Col < Width)
            Nds[threadIdx.y][threadIdx.x] = N[(ph * TILE_WIDTH + threadIdx.y) * Width + Col];
        else
            Nds[threadIdx.y][threadIdx.x] = 0.0f;
        __syncthreads();

        for (int k = 0; k < TILE_WIDTH; ++k) {
            Pvalue += Mds[threadIdx.y][k] * Nds[k][threadIdx.x];
        }
        __syncthreads();
    }
    if (Row < Width && Col < Width) {
        P[Row * Width + Col] = Pvalue;
    }
}
```

Tested tile widths: $T \in \{2, 4, 8, 16, 32\}$.

### Variant 3: Vectorized `float4` Thread-Coarsened Tiled GEMM

To decouple tile size from block size, each thread owns **four consecutive columns** in its row (`Col = bx * TILE_WIDTH + 4 * tx`) and accumulates into a register vector `float4 Pvalue`. The block shrinks along $x$ to `dimBlock(TILE_WIDTH / 4, TILE_WIDTH, 1)`, while the grid stays `(ceil(Width / TILE_WIDTH), ceil(Width / TILE_WIDTH), 1)`. Because `TILE_WIDTH / 4` must be at least $1$, the $2 \times 2$ tile is omitted and $T \in \{4, 8, 16, 32\}$ are tested.

Shared memory stores tiles directly as `float4` arrays (`Mds[TILE_WIDTH][TILE_WIDTH / 4]` and `Nds[TILE_WIDTH][TILE_WIDTH / 4]`), so each thread copies one `float4` from `M` and one `float4` from `N` per phase using `reinterpret_cast<float4*>`:

```cpp
__global__ void matrixMulKernel(float* M, float* N, float* P, int Width) {
    __shared__ float4 Mds[TILE_WIDTH][TILE_WIDTH / 4];
    __shared__ float4 Nds[TILE_WIDTH][TILE_WIDTH / 4];

    int ty = threadIdx.y, tx = threadIdx.x;
    int Row = blockIdx.y * TILE_WIDTH + ty;
    int Col = blockIdx.x * TILE_WIDTH + 4 * tx;
    float4 Pvalue = make_float4(0, 0, 0, 0);

    for (int ph = 0; ph < (Width + TILE_WIDTH - 1) / TILE_WIDTH; ++ph) {
        int Mcol = ph * TILE_WIDTH + 4 * tx;
        int Nrow = ph * TILE_WIDTH + ty;

        if (Row < Width && Mcol + 3 < Width)
            Mds[ty][tx] = *reinterpret_cast<float4*>(&M[Row * Width + Mcol]);
        else
            Mds[ty][tx] = make_float4(0, 0, 0, 0);

        if (Nrow < Width && Col + 3 < Width)
            Nds[ty][tx] = *reinterpret_cast<float4*>(&N[Nrow * Width + Col]);
        else
            Nds[ty][tx] = make_float4(0, 0, 0, 0);
        __syncthreads();

        for (int k = 0; k < TILE_WIDTH / 4; ++k) {
            float4 a = Mds[ty][k];
            float values[4] = {a.x, a.y, a.z, a.w};
            for (int j = 0; j < 4; ++j) {
                float4 b = Nds[4 * k + j][tx];
                Pvalue.x += values[j] * b.x;
                Pvalue.y += values[j] * b.y;
                Pvalue.z += values[j] * b.z;
                Pvalue.w += values[j] * b.w;
            }
        }
        __syncthreads();
    }
    if (Row < Width && Col + 3 < Width) {
        *reinterpret_cast<float4*>(&P[Row * Width + Col]) = Pvalue;
    }
}
```

**Alignment and boundary assumption:** `cudaMalloc` guarantees 256-byte base alignment, and `Width = 20000` is divisible by $4$, so every row base `Row * Width` is 16-byte aligned and every tile contains complete `float4` vectors. For arbitrary matrix widths where $4 \nmid W$, raw `reinterpret_cast<float4*>` would fault on misaligned odd rows and the `Col + 3 < Width` guard would drop $1$–$3$ trailing columns; handling general widths requires scalar tail loops or padded matrix storage.

### Variant 4: Double-Buffered Vectorized Tiled GEMM

Variant 4 keeps the exact same `float4` layout, tile sizes ($T \in \{4, 8, 16, 32\}$), block shapes (`(T/4, T, 1)`), and inner loop as Variant 3, but doubles both shared-memory arrays and alternates between them with `buffer = ph % 2`, eliminating the trailing `__syncthreads()` at the bottom of the phase loop:

```cpp
__shared__ float4 Mds[2][TILE_WIDTH][TILE_WIDTH / 4];
__shared__ float4 Nds[2][TILE_WIDTH][TILE_WIDTH / 4];
// ...
for (int ph = 0; ph < (Width + TILE_WIDTH - 1) / TILE_WIDTH; ++ph) {
    int buffer = ph % 2;
    // Load Mds[buffer][ty][tx] and Nds[buffer][ty][tx] ...
    __syncthreads();

    for (int k = 0; k < TILE_WIDTH / 4; ++k) {
        float4 a = Mds[buffer][ty][k];
        float values[4] = {a.x, a.y, a.z, a.w};
        for (int j = 0; j < 4; ++j) {
            float4 b = Nds[buffer][4 * k + j][tx];
            Pvalue.x += values[j] * b.x;
            Pvalue.y += values[j] * b.y;
            Pvalue.z += values[j] * b.z;
            Pvalue.w += values[j] * b.w;
        }
    }
    // No trailing __syncthreads(): phase ph + 1 writes into (1 - buffer),
    // and all warps must cross phase (ph + 1)'s barrier before phase ph + 2
    // can overwrite `buffer`.
}
```

For $T = 32$ and $W = 20{,}000$ ($625$ phases), this reduces block-level barrier executions from $1{,}250$ to $625$ per thread block.

---

## Experimental Results and Analysis

### Measurement Setup and Baseline Conventions

- **Workload:** Square FP32 GEMM with $W = 20{,}000$ ($16\text{ TFLOPs}$ per run).
- **Metric:** Kernel-only execution time (seconds) from a single CUDA-event timed launch, excluding memory allocation and host–device transfers. Effective compute throughput is computed directly as $\text{TFLOP/s} = 16 / t_{\text{kernel}}$.
- **Comparison baseline:** All tiled variants report **time reduction** $(t_{\text{base}} - t) / t_{\text{base}} \times 100\%$ (with seconds saved $t_{\text{base}} - t$ in parentheses; negative values indicate slowdowns) and **speedup ratio** $t_{\text{base}} / t$ against the **$32 \times 32$ naive baseline ($t_{\text{base}} = 21.3736\text{ s}$)**.
- **Build configuration:** Compiled with `nvcc -arch=native` on a workstation GPU.

### Baseline: Naive Global-Memory GEMM

| Block Dimensions `(x, y, z)` | Threads / Block | Grid Dimensions `(x, y, z)` | Kernel Time (s) | Effective Throughput (TFLOP/s) |
| :---: | :---: | :---: | ---: | ---: |
| `(8, 8, 1)` | $64$ | `(2500, 2500, 1)` | `60.76` | `0.263` |
| `(16, 16, 1)` | $256$ | `(1250, 1250, 1)` | `21.4729` | `0.745` |
| `(32, 16, 1)` | $512$ | `(625, 1250, 1)` | `20.1708` | `0.793` |
| `(32, 32, 1)` | $1{,}024$ | `(625, 625, 1)` | `21.3736` | `0.749` |

Two block-geometry effects appear immediately before any shared memory is introduced:

- **Why `(8, 8, 1)` is nearly $3\times$ slower (`60.76 s`):** With `blockDim.x = 8`, a 32-thread warp spans four distinct matrix rows (`row` through `row + 3`). On every iteration of `k`, `M[row * width + k]` requests four addresses separated by $20{,}000 \times 4 = 80{,}000\text{ bytes}$ (four separate cache lines instead of a single uniform broadcast), while 64-thread blocks (2 warps/block) hit per-SM resident-block limits well before saturating warp slots.
- **Why `(32, 16, 1)` (`20.1708 s`) edges out `(32, 32, 1)` (`21.3736 s`):** Both have `blockDim.x = 32`, so every warp covers one row—`M[row * width + k]` broadcasts cleanly and `N[k * width + col]` coalesces across 32 consecutive floats (128 bytes). However, 512-thread blocks pack more flexibly onto SM warp-slot budgets than 1,024-thread blocks (for example, on an SM capped at 1,536 threads / 48 warps, 512-thread blocks achieve 3 resident blocks = 100% occupancy whereas 1,024-thread blocks fit only 1 block = 66.7%).

### Square Shared-Memory Tiling (Tile = Block)

| Tile Size | Block `(x, y, z)` | Grid `(x, y, z)` | Kernel Time (s) | Speedup vs. Naive `(32, 32, 1)` | Time Reduction (Seconds Saved) | Effective Throughput (TFLOP/s) |
| :---: | :---: | :---: | ---: | ---: | ---: | ---: |
| $2 \times 2$ | `(2, 2, 1)` | `(10000, 10000, 1)` | `637.694` | `0.0335×` | `-2883.56% (-616.3204 s)` | `0.025` |
| $4 \times 4$ | `(4, 4, 1)` | `(5000, 5000, 1)` | `120.759` | `0.1770×` | `-464.99% (-99.3854 s)` | `0.132` |
| $8 \times 8$ | `(8, 8, 1)` | `(2500, 2500, 1)` | `29.3914` | `0.7272×` | `-37.51% (-8.0178 s)` | `0.544` |
| $16 \times 16$ | `(16, 16, 1)` | `(1250, 1250, 1)` | `17.2349` | `1.2401×` | `19.36% (4.1387 s)` | `0.928` |
| $32 \times 32$ | `(32, 32, 1)` | `(625, 625, 1)` | `17.034` | `1.2548×` | `20.30% (4.3396 s)` | `0.939` |

Only tiles of $16 \times 16$ and $32 \times 32$ beat the naive $32 \times 32$ baseline, reaching a modest $1.25\times$ speedup (`17.034 s`). Notably, doubling tile size from $16 \times 16$ to $32 \times 32$ doubles theoretical global-memory reuse ($16\times \to 32\times$) yet trims runtime by only $1.17\%$ (`17.2349 s` $\to$ `17.034 s`), signaling that scalar shared-memory traffic and 1,024-thread block residency have become primary bottlenecks.

### Vectorized `float4` Thread-Coarsened Tiling (Tile > Block)

| Tile Size | Block `(x, y, z)` | Grid `(x, y, z)` | Kernel Time (s) | Speedup vs. Naive `(32, 32, 1)` | Time Reduction (Seconds Saved) | Effective Throughput (TFLOP/s) |
| :---: | :---: | :---: | ---: | ---: | ---: | ---: |
| $4 \times 4$ | `(1, 4, 1)` | `(5000, 5000, 1)` | `124.51` | `0.1717×` | `-482.54% (-103.1364 s)` | `0.129` |
| $8 \times 8$ | `(2, 8, 1)` | `(2500, 2500, 1)` | `26.7731` | `0.7983×` | `-25.26% (-5.3995 s)` | `0.598` |
| $16 \times 16$ | `(4, 16, 1)` | `(1250, 1250, 1)` | `14.9959` | `1.4253×` | `29.84% (6.3777 s)` | `1.067` |
| $32 \times 32$ | `(8, 32, 1)` | `(625, 625, 1)` | `7.41` | `2.8844×` | `65.33% (13.9636 s)` | `2.159` |

At $32 \times 32$, `float4` coarsening cuts execution time from `17.034 s` (scalar tiling) to `7.41 s`—a **$2.30\times$ speedup over scalar tiling** and **$2.88\times$ over naive GEMM**, despite using the exact same $32 \times 32$ tile footprint ($8\text{ KiB}$ shared memory) and the exact same nominal global-memory transfer volume ($2\text{ TB}$).

### Double-Buffered Vectorized Tiling

| Tile Size | Block `(x, y, z)` | Grid `(x, y, z)` | Kernel Time (s) | Speedup vs. Naive `(32, 32, 1)` | Time Reduction (Seconds Saved) | Effective Throughput (TFLOP/s) |
| :---: | :---: | :---: | ---: | ---: | ---: | ---: |
| $4 \times 4$ | `(1, 4, 1)` | `(5000, 5000, 1)` | `119.647` | `0.1786×` | `-459.79% (-98.2734 s)` | `0.134` |
| $8 \times 8$ | `(2, 8, 1)` | `(2500, 2500, 1)` | `26.9736` | `0.7924×` | `-26.20% (-5.6000 s)` | `0.593` |
| $16 \times 16$ | `(4, 16, 1)` | `(1250, 1250, 1)` | `14.8735` | `1.4370×` | `30.41% (6.5001 s)` | `1.076` |
| $32 \times 32$ | `(8, 32, 1)` | `(625, 625, 1)` | `7.37805` | `2.8969×` | `65.48% (13.99555 s)` | `2.169` |

Comparing single-buffered vs. double-buffered vectorized tiling head-to-head:

| Tile Size | Single-Buffered `float4` (s) | Double-Buffered `float4` (s) | Time Reduction (Double vs. Single) |
| :---: | ---: | ---: | ---: |
| $4 \times 4$ | `124.51` | `119.647` | `3.91%` |
| $8 \times 8$ | `26.7731` | `26.9736` | `-0.75%` |
| $16 \times 16$ | `14.9959` | `14.8735` | `0.82%` |
| $32 \times 32$ | `7.41` | `7.37805` | `0.43%` |

### Summary Across Best Configurations

| Kernel Variant | Best Tile / Block | Shared Memory / Block | Kernel Time (s) | Speedup vs. Naive `(32, 32, 1)` | Effective TFLOP/s |
| :--- | :---: | :---: | ---: | ---: | ---: |
| Naive global-memory GEMM | `(32, 32, 1)` baseline / `(32, 16, 1)` best | $0\text{ B}$ | `21.3736` / `20.1708` | `1.00×` / `1.06×` | `0.749` / `0.793` |
| Square tiled GEMM (scalar) | $32 \times 32$ / `(32, 32, 1)` | $8\text{ KiB}$ | `17.034` | `1.25×` | `0.939` |
| Vectorized `float4` coarsened GEMM | $32 \times 32$ / `(8, 32, 1)` | $8\text{ KiB}$ | `7.41` | `2.88×` | `2.159` |
| Double-buffered `float4` GEMM | $32 \times 32$ / `(8, 32, 1)` | $16\text{ KiB}$ | `7.37805` | `2.90×` | `2.169` |

---

## Takeaways, Failure Modes, and Next Optimizations

### 1. Why Small Tiles Regress Catastrophically

At $T = 2$ (`637.694 s`, $29.8\times$ slower than naive) and $T = 4$ (`120.759 s`–`124.51 s`, $\sim 5.7\times$ slower than naive), shared-memory tiling backfires completely:

- **Severe warp underutilization:** A $2 \times 2$ scalar block launches only $4$ threads per block ($12.5\%$ of a 32-thread warp); a $4 \times 4$ vectorized block `(1, 4, 1)` likewise uses only $4$ lanes per warp, and $8 \times 8$ `(2, 8, 1)` uses $16$ lanes ($50\%$). The remaining warp lanes sit idle on every instruction.
- **Barrier and phase-loop explosion:** At $T = 2$ and $W = 20{,}000$, each of the $10^8$ thread blocks executes $10{,}000$ phases ($20{,}000$ `__syncthreads()` calls) while gaining only a $2\times$ reduction in global loads—and each warp issues tiny, poorly coalesced $2$-float or $4$-float row slices.
- **Resident-block ceiling:** SMs cap the maximum number of concurrent thread blocks (typically 16–32 blocks per SM). With 4–16 threads per block, an SM hits its block-slot cap while utilizing only a tiny fraction of its warp slots.

### 2. Why `float4` Thread Coarsening Delivers the Largest Jump

Moving from $32 \times 32$ scalar tiling (`17.034 s`) to $32 \times 32$ `float4` coarsening (`7.41 s`, **$2.30\times$ faster**) illustrates that reducing global memory traffic is only half the battle:

- Global-memory reads and writes drop in instruction count by $4\times$ via 128-bit `float4` transactions.
- Shared-memory loads from `Mds` drop by $4\times$ because each loaded scalar is reused across four outputs in registers, lifting shared-memory intensity from $0.25$ to $0.40\text{ FLOP/B}$.
- Thread count per $32 \times 32$ block drops from $1{,}024$ to $256$, removing the $1{,}024$-thread-per-block residency penalty on SMs whose max thread capacity is not a multiple of $1{,}024$ (e.g., $1{,}536$ threads/SM).
- At $16 \times 16$, where scalar tiling already uses 256-thread blocks (`(16, 16, 1)`) and vectorized tiling shrinks to 64-thread blocks (`(4, 16, 1)`), the gain is much smaller (`17.2349 s` $\to$ `14.9959 s`, $1.15\times$), confirming that block residency and sufficient threads per block matter alongside vectorization.

### 3. Why Synchronous Double Buffering Yields Only a Marginal Gain

Double buffering reduces runtime by just **$0.43\%$** at $32 \times 32$ (`7.41 s` $\to$ `7.37805 s`), **$0.82\%$** at $16 \times 16$, and regresses by **$-0.75\%$** at $8 \times 8$ (while saving **$3.91\%$** at $4 \times 4$, where $5{,}000$ phases make barrier overhead a slightly larger fraction of total time). Three factors explain why the gain is small:

1. **Same work and same memory instructions:** Both kernels perform identical `float4` global loads, shared loads, stores, and FMAs over identical tiles.
2. **No true async copy/compute overlap:** This implementation uses synchronous loads into `Mds[buffer]`/`Nds[buffer]` followed immediately by `__syncthreads()` before computing on `buffer`. It removes one barrier per phase (allowing faster warps to start issuing phase `ph + 1` loads slightly earlier), but it does **not** use `cp.async` or explicit intra-thread prefetch pipelining to overlap a thread's next-tile global load with its current-tile FMA loop.
3. **Doubled shared-memory footprint:** At $T = 32$, static shared memory per block grows from $8\text{ KiB}$ to $16\text{ KiB}$. Doubling the per-block shared-memory footprint shrinks the remaining unified L1 cache partition on Ada/Ampere SMs (which share a $128\text{ KiB}$ L1/SMEM block with up to $100\text{ KiB}$ configurable for shared memory, while $48\text{ KiB}$ is only the default per-block static limit), or halves block residency under smaller SMEM/SM budgets or carveouts, counteracting much of the modest barrier savings.

### 4. Shared-Memory Bank Conflicts and the Padding Fix

Analyzing all four variants on 32-bank shared memory (4 bytes per bank):

- **Naive GEMM:** No shared memory, hence no bank conflicts.
- **Square scalar tiled GEMM (`T = 32`, `dimBlock(32, 32, 1)`):** Conflict-free. Each warp covers a single row (`tx = 0..31`), so loading `Mds[ty][tx]` and `Nds[ty][tx]` hits 32 distinct banks (`0..31`), reading `Mds[ty][k]` broadcasts a single address to all 32 lanes, and reading `Nds[k][tx]` hits 32 distinct banks. (Smaller square tiles such as $16 \times 16$ and $8 \times 8$ remain conflict-free as well because rows within a warp land on disjoint bank slices and `Nds[k][tx]` multicasts cleanly.)
- **Vectorized and double-buffered `float4` GEMM (`T = 32`, `dimBlock(8, 32, 1)`):** Suffers **4-way bank conflicts** when reading `Mds`, while tile stores and `Nds` reads remain conflict-free:
  - Because `blockDim.x = 8`, one 32-thread warp spans **4 consecutive rows** (`ty = 4g + 0..3`), with `tx = 0..7` in each row.
  - In `float4 Mds[32][8]`, each row occupies $8 \times 4 = 32$ floats ($128\text{ B}$), so row stride is an exact multiple of $32$ banks. Consequently, `Mds[r][c]` occupies banks $\{4c, 4c+1, 4c+2, 4c+3\}$ regardless of `r`.
  - **Tile stores (`Mds[ty][tx]`, `Nds[ty][tx]`):** Every group of 8 consecutive threads (`tx = 0..7` in one row) writes $8 \times 16\text{ B} = 128\text{ B}$ across all 32 distinct banks (`0..31`), so 128-bit shared stores proceed without bank conflicts.
  - **`Nds` reads (`Nds[4*k + j][tx]`):** All 4 rows in a warp read the same shared row `4*k + j`; lanes sharing `tx` multicast the same address while `tx = 0..7` span all 32 distinct banks—conflict-free.
  - **`Mds` reads (`Mds[ty][k]`):** Within each row of 8 lanes, threads read the same `float4` (broadcast), but the **4 different rows** in the warp read 4 distinct addresses (`Mds[4g+0][k]` through `Mds[4g+3][k]`) that all map to the **exact same 4 banks** $\{4k, \dots, 4k+3\}$, creating a **4-way bank conflict**. Double buffering (`Mds[2][32][8]`) leaves intra-tile row stride unchanged and has the identical conflict pattern.

**Proposed fix (not yet benchmarked):** Pad each row of `Mds` by one unused `float4` (preserving 16-byte alignment for `float4` accesses):

```cpp
__shared__ float4 Mds[TILE_WIDTH][TILE_WIDTH / 4 + 1];       // single-buffered
__shared__ float4 Mds[2][TILE_WIDTH][TILE_WIDTH / 4 + 1];    // double-buffered
```

At $T = 32$, each row now spans $9 \times 4 = 36$ floats ($36 \equiv 4 \pmod{32}$). For any fixed `k`, the four rows in a warp shift by $4$ banks each—mapping to 16 completely disjoint banks (`{4k..4k+3}`, `{4k+4..4k+7}`, `{4k+8..4k+11}`, `{4k+12..4k+15}` mod 32)—while each individual row's 8 threads still touch all 32 distinct banks during tile loads. At $T = 32$, padding adds $32 \times 16 = 512\text{ B}$ (single-buffered) or $1{,}024\text{ B}$ (double-buffered) per block.

### 5. Beyond $2.17\text{ TFLOP/s}$

Even the fastest kernel here ($2.169\text{ TFLOP/s}$) leaves substantial headroom compared to production libraries such as cuBLAS. Natural next steps on this progression are: (1) padding `Mds` to eliminate the 4-way bank conflict, (2) 2D register blocking (e.g., computing an $8 \times 8$ output sub-tile per thread to raise shared-memory intensity from $0.40$ to $2.0\text{ FLOP/B}$), (3) true software pipelining with register prefetching or `cp.async` to genuinely overlap global-memory latency with FMA execution, and (4) supporting arbitrary non-multiple-of-4 matrix dimensions and `size_t` byte offsets.
