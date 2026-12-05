---
title: "2D Convolution in CUDA: Constant Memory, Shared-Memory Tiling, and Cached-Halo Tradeoffs"
course: CMPT 479/982
type: assignment
blog-ready-status: true
published: true
published_url: "https://tailuannguyen.com/posts/cuda-2d-convolution-tiling-and-caching.html"
published_date: 2026-12-05
slug: cuda-2d-convolution-tiling-and-caching
publish_target: blog
date: 2026-10-16
updated: 2026-12-04
tags:
  - cmpt479
  - cuda/convolution
  - shared-memory
---

# 2D Convolution in CUDA: Constant Memory, Shared-Memory Tiling, and Cached-Halo Tradeoffs

## Problem and Motivation

Two-dimensional stencil operations—such as image smoothing, edge detection, and convolutional layers—compute every output pixel as a weighted sum over a local neighborhood of input pixels. On a GPU, the core performance challenge is not raw floating-point arithmetic, but **memory bandwidth and redundant neighborhood reads**.

Consider applying a $5 \times 5$ single-precision (FP32) filter to a $20{,}000 \times 20{,}000$ matrix ($4 \times 10^8$ elements). Each buffer occupies $1.6\text{ GB}$ ($4 \times 10^8 \times 4\text{ bytes}$), so even an idealized implementation that reads every input element once and writes every output element once must move $3.2\text{ GB}$ across device memory for $20\text{ GFLOPs}$ of work ($50\text{ FLOPs}$ per output). In a naive thread-per-output CUDA kernel, adjacent threads read heavily overlapping $5 \times 5$ windows from global memory and repeatedly fetch the same $25$ filter weights.

To examine how CUDA's memory hierarchy and thread-block geometry interact on this bandwidth-bound workload, four progressive kernel designs were implemented and benchmarked across $32 \times 32$, $16 \times 16$, and $8 \times 8$ thread-block configurations:

1. **Global-memory baseline**: every thread reads both the $5 \times 5$ input window and the $5 \times 5$ filter directly from global memory.
2. **Constant-memory filter broadcast**: the $100$-byte filter resides in `__constant__` memory so all lanes in a warp broadcast each weight from the constant cache.
3. **Halo-loaded shared-memory tiling**: each $T \times T$ thread block cooperatively loads a $T \times T$ input tile—including a $r$-pixel halo on all four sides—into `__shared__` memory, and the interior $(T - 2r) \times (T - 2r)$ threads compute outputs with a branch-free inner loop.
4. **Shared-memory interior with cached halos**: each $T \times T$ thread block loads only its $T \times T$ interior input tile into shared memory; all $T^2$ valid threads compute outputs, reading interior taps from shared memory and falling back to L1/L2-cached global memory for halo taps.

## Mathematical and Architectural Foundations

### Discrete 2D Convolution and Boundary Semantics

Given an input matrix $N \in \mathbb{R}^{H \times W}$ and a square filter $F \in \mathbb{R}^{(2r+1) \times (2r+1)}$ of radius $r$, all four kernels evaluate the zero-padded 2D stencil:

$$
P[i, j] = \sum_{u=0}^{2r} \sum_{v=0}^{2r} F[u, v]\, \tilde{N}[i - r + u,\, j - r + v],
$$

where $0 \le i < H$, $0 \le j < W$, and $\tilde{N}$ denotes the zero-padded extension of $N$:

$$
\tilde{N}[y, x] = \begin{cases}
N[y, x], & \text{if } 0 \le y < H \text{ and } 0 \le x < W, \\
0, & \text{otherwise.}
\end{cases}
$$

Equivalently, rewriting in centered offsets $a = u - r \in \{-r, \dots, r\}$ and $b = v - r \in \{-r, \dots, r\}$ gives $P[i, j] = \sum_{a=-r}^{r} \sum_{b=-r}^{r} F[a + r, b + r]\, \tilde{N}[i + a, j + b]$. Strictly speaking, because the filter indices $(u, v)$ are not reflected to $(2r - u, 2r - v)$, this operation is **2D discrete cross-correlation** (standard across CUDA stencil literature and deep learning). Because the benchmark filter is centrosymmetric ($F[u, v] = F[2r - u, 2r - v]$), cross-correlation and mathematical 2D convolution produce identical outputs.

The benchmark uses $W = H = 20{,}000$, filter radius $r = 2$ ($2r + 1 = 5$, $100\text{ bytes}$ in FP32), and the normalized symmetric low-pass filter ($\sum_{u,v} F[u, v] = 1.0$):

$$
F = \begin{bmatrix}
0.01 & 0.02 & 0.04 & 0.02 & 0.01 \\
0.02 & 0.05 & 0.08 & 0.05 & 0.02 \\
0.04 & 0.08 & 0.12 & 0.08 & 0.04 \\
0.02 & 0.05 & 0.08 & 0.05 & 0.02 \\
0.01 & 0.02 & 0.04 & 0.02 & 0.01
\end{bmatrix}.
$$

### Theoretical Arithmetic Intensity and Memory Bounds

Counting each multiply-add as $2\text{ FLOPs}$, every interior output element performs $2(2r + 1)^2 = 50\text{ FLOPs}$. Modeling global-memory traffic without hardware caches illustrates why stencil kernels are memory-bound (see [[gpu_memory_and_performance]] for the roofline model and memory hierarchy):

- **Uncached global-memory baseline (theoretical lower bound on intensity)**: reading $25$ input floats ($100\text{ B}$), $25$ filter floats ($100\text{ B}$), and writing $1$ output float ($4\text{ B}$) totals $204\text{ B}$ per output, giving $I_{\text{base}} = 50 / 204 \approx 0.245\text{ FLOP/B}$.
- **Constant-memory filter, uncached input (theoretical)**: removing filter DRAM reads leaves $104\text{ B}$ per output, or $I_{\text{const}} = 50 / 104 \approx 0.481\text{ FLOP/B}$.
- **Halo-loaded shared-memory tiling (theoretical, ignoring inter-block L2 reuse)**: a $T \times T$ block reads $T^2$ input floats ($4T^2\text{ B}$) and writes $O^2 = (T - 2r)^2$ output floats ($4O^2\text{ B}$) for $50\,O^2\text{ FLOPs}$:

$$
I_{\text{tiled}}(T, r) = \frac{50\,(T - 2r)^2}{4\left(T^2 + (T - 2r)^2\right)} = \frac{12.5}{1 + \left(\frac{T}{T - 2r}\right)^2}.
$$

  For $r = 2$, this yields $2.50\text{ FLOP/B}$ at $T = 8$, $4.50\text{ FLOP/B}$ at $T = 16$, and $5.42\text{ FLOP/B}$ at $T = 32$.
- **Ideal single-pass bound (theoretical)**: reading every input once and writing every output once ($8\text{ B}$/element) caps arithmetic intensity at $I_{\text{ideal}} = 50 / 8 = 6.25\text{ FLOP/B}$.

Even at the $6.25\text{ FLOP/B}$ ceiling, a $5 \times 5$ FP32 convolution sits well inside the memory-bandwidth-bound region of modern GPUs—meaning hardware cache behavior, instruction overhead, and warp execution efficiency strongly shape realized runtime.

### Constant Memory Cache Broadcast

In the filter loop, every active thread in a warp indexes the exact same coefficient `F[fRow][fCol]` at a given `(fRow, fCol)` step. Placing `F` in `__constant__` memory routes these uniform reads through the SM's dedicated constant cache, which can broadcast a single $4$-byte value to all $32$ warp lanes in one transaction without consuming general-purpose global-memory bandwidth.

### Input-Tile vs. Output-Tile Shared-Memory Tradeoff

Shared-memory tiling introduces a fundamental tradeoff between **halo-loading efficiency** and **inner-loop control flow**:

- **Halo-loaded tiling (input-tile-sized blocks)**: launching $T \times T$ threads loads both the $(T - 2r) \times (T - 2r)$ interior and the $r$-pixel border into `__shared__` memory. After `__syncthreads()`, every interior thread reads all $25$ stencil neighbors exclusively from shared memory with **zero boundary checks inside the inner loop**. The cost is idle halo threads during computation and a larger grid of $\lceil W / (T - 2r) \rceil \times \lceil H / (T - 2r) \rceil$ blocks. The fraction of threads in a full block that compute outputs is:

$$
\eta(T, r) = \frac{(T - 2r)^2}{T^2}.
$$

- **Cached-halo tiling (output-tile-sized blocks)**: launching $T \times T$ threads loads only the $T \times T$ interior tile into shared memory, keeping $100\%$ of valid threads active during output computation and shrinking the grid back to $\lceil W / T \rceil \times \lceil H / T \rceil$ blocks. Any filter tap that crosses the tile boundary falls back to a global-memory read, relying on L1/L2 caches populated by adjacent blocks. However, every tap inside the $5 \times 5$ loop now executes four tile-bounds comparisons and branches between shared memory (`N_s`) and global memory (`N`), introducing instruction overhead and warp divergence (see [[cuda_grids_gpu_architecture_and_scheduling]]).

## Implementation Details

### Workload, Build Configuration, Verification, and Timing Scope

All four programs share the same host driver structure:

- **Input matrix**: $20{,}000 \times 20{,}000$ FP32 array stored in row-major order, initialized to $0.5$ on even-indexed rows ($i \bmod 2 = 0$) and $0.4$ on odd-indexed rows ($i \bmod 2 = 1$).
- **Build flags**: compiled via `Makefile` with `nvcc -arch=native -x cu -DOPTION=<1|2|3>`, where `OPTION` selects tile/block dimensions `32x32` (`1`), `16x16` (`2`), or `8x8` (`3`).
- **Timing scope**: each binary records a **single kernel launch** bracketed by `cudaEventRecord(start)` and `cudaEventRecord(stop)` followed by `cudaEventSynchronize(stop)` and `cudaEventElapsedTime`. Reported runtimes therefore measure **kernel execution only**—excluding `cudaMalloc`, host-to-device `cudaMemcpy`, `cudaMemcpyToSymbol`, and device-to-host `cudaMemcpy`—with no warm-up launch or multi-run averaging.
- **Correctness verification**: after copying `P` back to the host, every program verifies eight corner, edge, and interior coordinates against analytical values within `1e-6f`:

| Coordinate $(i, j)$ | Region | Expected $P[i, j]$ |
|---|---|---:|
| $(0, 0)$ | Top-left corner (even row, zero-padded top & left) | `0.215000` |
| $(0, 1)$ | Top edge (even row, zero-padded top & 1 col left) | `0.285000` |
| $(1, 0)$ | Left edge (odd row, zero-padded left & 1 row top) | `0.274000` |
| $(1, 1)$ | Near top-left corner (odd row, 1-pixel zero border) | `0.364000` |
| $(5000, 5000)$, $(10000, 10000)$, $(15000, 15000)$ | Full interior (even row: $0.56 \times 0.5 + 0.44 \times 0.4$) | `0.456000` |
| $(19999, 19999)$ | Bottom-right corner (odd row, zero-padded bottom & right) | `0.199000` |

### Global-Memory Baseline

Each thread maps one-to-one to an output element `(outRow, outCol)` over a grid of $\lceil W / B_x \rceil \times \lceil H / B_y \rceil$ blocks (exact multiples for $20{,}000$ at $B \in \{32, 16, 8\}$). Both the input array `N` and flattened filter `F` live in global memory, and each inner-loop iteration guards against out-of-bounds indices to implement zero padding:

```cpp
__global__ void convolution_2D_basic_kernel(float *N, float *F, float *P, int r, int Width, int Height) {
    int outCol = blockIdx.x * blockDim.x + threadIdx.x;
    int outRow = blockIdx.y * blockDim.y + threadIdx.y;
    float Pvalue = 0.0f;
    if (outRow >= Height || outCol >= Width) return;

    for (int fRow = 0; fRow < 2 * r + 1; fRow++) {
        for (int fCol = 0; fCol < 2 * r + 1; fCol++) {
            int inRow = outRow - r + fRow;
            int inCol = outCol - r + fCol;
            if (inRow >= 0 && inRow < Height && inCol >= 0 && inCol < Width) {
                Pvalue += F[fRow * (2 * r + 1) + fCol] * N[inRow * Width + inCol];
            }
        }
    }
    P[outRow * Width + outCol] = Pvalue;
}
```

### Constant-Memory Filter Broadcast

The second kernel keeps the exact thread-to-output mapping and grid geometry of the baseline, but declares a file-scope constant array and populates it on the host via `cudaMemcpyToSymbol` prior to starting the CUDA event timer:

```cpp
#define F_RADIUS 2
constexpr int f_width = 2 * F_RADIUS + 1;
__constant__ float F[f_width][f_width];
```

Inside the kernel, the filter read becomes `F[fRow][fCol]` instead of indexing a global device pointer, eliminating global-memory filter allocation and per-thread filter pointer traffic. Note that both the baseline and constant-memory kernels pass `int r` as a runtime parameter to the loop bound `2 * r + 1`, whereas the two tiled kernels below use the compile-time constant `f_width`.

### Halo-Loaded Shared-Memory Tiling

Each block launches `IN_TILE_DIM` $\times$ `IN_TILE_DIM` threads ($T \times T$) to load the full input tile including halos (`4096 B`, `1024 B`, or `256 B` of shared memory per block for $T = 32, 16, 8$), while the grid is sized by `OUT_TILE_DIM = IN_TILE_DIM - 2 * F_RADIUS` ($28$, $12$, or $4$). Every thread loads one element (or `0.0f` if outside the image) into `N_s`, synchronizes at `__syncthreads()`, and only interior threads execute the completely branch-free $5 \times 5$ multiply-accumulate loop:

```cpp
int col = blockIdx.x * OUT_TILE_DIM + threadIdx.x - F_RADIUS;
int row = blockIdx.y * OUT_TILE_DIM + threadIdx.y - F_RADIUS;

__shared__ float N_s[IN_TILE_DIM][IN_TILE_DIM];
if (row >= 0 && row < Height && col >= 0 && col < Width) {
    N_s[threadIdx.y][threadIdx.x] = N[row * Width + col];
} else {
    N_s[threadIdx.y][threadIdx.x] = 0.0f;
}
__syncthreads();

int tileCol = threadIdx.x - F_RADIUS;
int tileRow = threadIdx.y - F_RADIUS;
if (col >= 0 && col < Width && row >= 0 && row < Height) {
    if (tileCol >= 0 && tileCol < OUT_TILE_DIM && tileRow >= 0 && tileRow < OUT_TILE_DIM) {
        float Pvalue = 0.0f;
        for (int fRow = 0; fRow < f_width; fRow++) {
            for (int fCol = 0; fCol < f_width; fCol++) {
                Pvalue += F[fRow][fCol] * N_s[tileRow + fRow][tileCol + fCol];
            }
        }
        P[row * Width + col] = Pvalue;
    }
}
```

### Shared-Memory Interior with Cached Halos

The fourth kernel sets `OUT_TILE_DIM = IN_TILE_DIM` ($T \times T$), restoring the smaller grid dimensions of the untiled kernels. Each thread loads its own interior element `N[row * Width + col]` into `N_s[threadIdx.y][threadIdx.x]` (zeroing out-of-bounds ghost cells if `Width`/`Height` were not multiples of $T$). After `__syncthreads()`, every valid thread computes an output element, selecting shared memory when `(tileRow, tileCol)` lies inside `[0, IN_TILE_DIM)` and issuing a bounds-checked global load otherwise:

```cpp
if (col < Width && row < Height) {
    float Pvalue = 0.0f;
    for (int fRow = 0; fRow < f_width; fRow++) {
        for (int fCol = 0; fCol < f_width; fCol++) {
            int tileCol = (int)threadIdx.x - F_RADIUS + fCol;
            int tileRow = (int)threadIdx.y - F_RADIUS + fRow;
            if (tileCol >= 0 && tileCol < IN_TILE_DIM &&
                tileRow >= 0 && tileRow < IN_TILE_DIM) {
                Pvalue += F[fRow][fCol] * N_s[tileRow][tileCol];
            } else if (row - F_RADIUS + fRow >= 0 && row - F_RADIUS + fRow < Height &&
                       col - F_RADIUS + fCol >= 0 && col - F_RADIUS + fCol < Width) {
                Pvalue += F[fRow][fCol] * N[(row - F_RADIUS + fRow) * Width + col - F_RADIUS + fCol];
            }
        }
    }
    P[row * Width + col] = Pvalue;
}
```

## Experimental Results and Analysis

All timings below are single-run CUDA event kernel times on the $20{,}000 \times 20{,}000$ FP32 input with the $5 \times 5$ filter ($r = 2$). Effective bandwidth is computed strictly as a lower-bound throughput metric from the minimum $3.2\text{ GB}$ read-plus-write footprint divided by kernel time ($3.2 \times 10^9\text{ B} / t$).

### Overall Performance Across Kernels and Block Configurations

| Kernel variant | Block / Input tile | Output tile | Grid dimensions | Total blocks | Kernel time (s) | Eff. min-traffic BW (GB/s) | Speedup vs. $32 \times 32$ global baseline |
|---|---|---|---|---:|---:|---:|---:|
| Global-memory baseline | $32 \times 32$ | $32 \times 32$ | $(625, 625, 1)$ | $390{,}625$ | `0.0496791` | `64.4` | `1.0000×` |
| Global-memory baseline | $16 \times 16$ | $16 \times 16$ | $(1250, 1250, 1)$ | $1{,}562{,}500$ | `0.0330292` | `96.9` | `1.5041×` |
| Global-memory baseline | $8 \times 8$ | $8 \times 8$ | $(2500, 2500, 1)$ | $6{,}250{,}000$ | `0.0393772` | `81.3` | `1.2616×` |
| Constant-memory filter | $32 \times 32$ | $32 \times 32$ | $(625, 625, 1)$ | $390{,}625$ | `0.0484516` | `66.0` | `1.0253×` |
| Constant-memory filter | $16 \times 16$ | $16 \times 16$ | $(1250, 1250, 1)$ | $1{,}562{,}500$ | `0.0299118` | `107.0` | `1.6609×` |
| Constant-memory filter | $8 \times 8$ | $8 \times 8$ | $(2500, 2500, 1)$ | $6{,}250{,}000$ | `0.0339231` | `94.3` | `1.4645×` |
| Halo-loaded shared-memory | $32 \times 32$ | $28 \times 28$ | $(715, 715, 1)$ | $511{,}225$ | `0.0344361` | `92.9` | `1.4426×` |
| Halo-loaded shared-memory | $16 \times 16$ | $12 \times 12$ | $(1667, 1667, 1)$ | $2{,}778{,}889$ | **`0.0280516`** | **`114.1`** | **`1.7710×`** |
| Halo-loaded shared-memory | $8 \times 8$ | $4 \times 4$ | $(5000, 5000, 1)$ | $25{,}000{,}000$ | `0.0648161` | `49.4` | `0.7665×` |
| Shared interior + cached halo | $32 \times 32$ | $32 \times 32$ | $(625, 625, 1)$ | $390{,}625$ | `0.0669170` | `47.8` | `0.7424×` |
| Shared interior + cached halo | $16 \times 16$ | $16 \times 16$ | $(1250, 1250, 1)$ | $1{,}562{,}500$ | `0.0404163` | `79.2` | `1.2292×` |
| Shared interior + cached halo | $8 \times 8$ | $8 \times 8$ | $(2500, 2500, 1)$ | $6{,}250{,}000$ | `0.0404879` | `79.0` | `1.2270×` |

The fastest overall configuration is **halo-loaded shared-memory tiling with a $16 \times 16$ input tile ($12 \times 12$ output tile)** at **`0.0280516 s`** (`114.1 GB/s` effective minimum-traffic bandwidth, `713.0 GFLOP/s`), achieving a **`1.7710×`** speedup over the $32 \times 32$ global-memory baseline.

### Constant Memory vs. Global-Memory Baseline (Fixed vs. Matched Block Size)

Comparing against a single fixed $32 \times 32$ baseline mixes two distinct effects: changing the block size (which by itself yields a `1.5041×` speedup from $32 \times 32$ to $16 \times 16$ in the global baseline) and moving the filter to constant memory. Isolating matched block sizes reveals the true contribution of constant memory:

| Block dimensions | Global baseline (s) | Constant memory (s) | Speedup vs. fixed $32 \times 32$ baseline | Speedup vs. matching global block | Runtime reduction vs. matching global block |
|---|---:|---:|---:|---:|---:|
| $32 \times 32$ | `0.0496791` | `0.0484516` | `1.0253×` | `1.0253×` | `-2.47%` |
| $16 \times 16$ | `0.0330292` | `0.0299118` | `1.6609×` | `1.1042×` | `-9.44%` |
| $8 \times 8$ | `0.0393772` | `0.0339231` | `1.4645×` | `1.1608×` | `-13.85%` |

Constant memory consistently accelerates every block geometry by $2.47\%$ to $13.85\%$, but block-size selection ($16 \times 16$ vs. $32 \times 32$) accounts for the majority of the `1.6609×` fixed-baseline speedup.

### Halo-Loaded Tiling vs. Cached-Halo Tiling Across Tile Sizes

Comparing the two shared-memory kernels directly at identical input tile sizes exposes the crossover predicted by the halo-efficiency ratio $\eta(T, 2) = (T - 4)^2 / T^2$:

| Input tile $T \times T$ | Halo-loaded outputs / block | Halo-loaded active threads $\eta$ | Cached-halo outputs / block | Block-count ratio (halo / cached) | Halo-loaded time (s) | Cached-halo time (s) | Speedup (cached vs. matching halo) | Speedup (cached vs. matching const-mem) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| $32 \times 32$ | $784$ | `76.56%` | $1024$ | `1.31×` | `0.0344361` | `0.0669170` | `0.5146×` | `0.7241×` |
| $16 \times 16$ | $144$ | `56.25%` | $256$ | `1.78×` | `0.0280516` | `0.0404163` | `0.6941×` | `0.7401×` |
| $8 \times 8$ | $16$ | `25.00%` | $64$ | `4.00×` | `0.0648161` | `0.0404879` | **`1.6009×`** | `0.8379×` |

Two critical findings emerge from this table:

1. **Tile-size crossover between the two shared-memory kernels**: cached-halo tiling is **`1.6009×` faster** than halo-loaded tiling at $8 \times 8$, but slower at $16 \times 16$ (`0.6941×`) and nearly twice as slow at $32 \times 32$ (`0.5146×`).
2. **Cached-halo underperforms the untiled constant-memory kernel everywhere**: across all three tile sizes, the cached-halo kernel is slower than simply reading the input through L1/L2 caches with a constant-memory filter (`0.7241×` at $32 \times 32$, `0.7401×` at $16 \times 16$, and `0.8379×` at $8 \times 8$). Meanwhile, halo-loaded tiling outperforms matching constant-memory runs at $32 \times 32$ (`1.4070×`) and $16 \times 16$ (`1.0663×`), and collapses only at $8 \times 8$ (`0.5234×`).

## Takeaways and Failure Modes

### 1. Why Constant Memory Gives Modest, Block-Dependent Gains

The $5 \times 5$ filter occupies only $100\text{ bytes}$—less than two cache lines—so even when stored in global memory, L1/L2 caches retain the filter weights across iterations. Moving `F` to `__constant__` memory removes L1 cache pressure and converts uniform warp reads into single-cycle constant-cache broadcasts, cutting matched-block runtime by $2.47\%$–$13.85\%$. Because all input and output traffic remains untouched, the overall gain is bounded.

### 2. Block-Size Selection Can Dominate Algorithmic Changes

Switching from $32 \times 32$ ($1024$ threads/block) to $16 \times 16$ ($256$ threads/block) cuts the global-memory baseline time by $33.5\%$ (`49.68 ms` $\to$ `33.03 ms`) before any memory-space optimization is applied. Large $1024$-thread blocks restrict block-scheduling granularity on SMs whose maximum resident thread count is not an integer multiple of $1024$ (for example, $1536$ threads/SM allows only one $1024$-thread block—$66.7\%$ occupancy—versus six $256$-thread blocks at $100\%$ occupancy) and widen `__syncthreads()` barrier stalls. Always compare kernel optimizations at matched block geometries as well as against the fastest tuned baseline.

### 3. Why Halo-Loaded vs. Cached-Halo Flips Across Tile Sizes

- **At $8 \times 8$ (cached-halo wins `1.6009×`)**: a radius-$2$ halo consumes $48$ of the $64$ threads in a halo-loaded block, leaving only $16$ active compute threads ($25\%$). Each of the block's two warps has only $8/32$ active lanes during the inner loop, and the grid inflates $4\times$ to $25{,}000{,}000$ blocks, multiplying scheduling, tile-load, and barrier overhead. Cached-halo tiling restores $64$ outputs per block and cuts block count by $4\times$.
- **At $16 \times 16$ and $32 \times 32$ (halo-loaded wins)**: active compute utilization climbs to $56.25\%$ and $76.56\%$, and once `N_s` is loaded, every active thread executes a completely **branch-free** $25$-tap inner loop purely from shared memory. By contrast, the cached-halo kernel evaluates four tile-boundary checks and a shared-vs-global branch on every single tap. For a $32 \times 32$ block where each warp spans one horizontal row of $32$ threads, edge lanes (`threadIdx.x` $\in \{0, 1, 30, 31\}$) diverge from interior lanes on $20$ of the $25$ filter taps (`fCol != 2`), serializing both the shared-memory (`LDS`) and global-memory (`LDG` + four bounds checks + address arithmetic) paths inside the same warp.

### 4. Why Cached-Halo Loses to Untiled Constant Memory

On GPUs with effective L1/L2 caches, an untiled constant-memory kernel already achieves high cache hit rates across overlapping neighbor reads without paying for shared-memory staging (`STS`), block barriers (`__syncthreads()`), or divergent shared-vs-global inner-loop branches. Hybrid cached-halo tiling only pays off when either (a) the halo-to-tile ratio is large relative to an input-tiled kernel and the inner loop is restructured to separate interior warps from boundary warps, or (b) filter radii are large enough that shared-memory reuse outweighs branch and barrier costs.

### 5. Implementation Caveats and Subtle Edge Cases

Inspecting the four source implementations highlights several practical CUDA engineering lessons:

- **Compile-time vs. runtime loop bounds**: the two tiled kernels bound their loops with `constexpr int f_width` (enabling compiler unrolling of the $5 \times 5$ stencil), whereas the baseline and constant-memory kernels pass `int r` at runtime and loop to `2 * r + 1`. Making the loop bound compile-time constant in the constant-memory kernel would likely narrow the remaining $6.6\%$ gap between $16 \times 16$ constant memory (`29.91 ms`) and $16 \times 16$ halo-loaded tiling (`28.05 ms`).
- **Unaligned global memory access in halo-loaded tiling**: indexing `col = blockIdx.x * OUT_TILE_DIM + threadIdx.x - F_RADIUS` shifts global loads and stores by `-2` floats and steps across blocks by `OUT_TILE_DIM` $\in \{28, 12, 4\}$—none of which align to $32$-float ($128$-byte) cache lines—splitting warp transactions across cache-line boundaries and masking edge lanes during output writes.
- **32-bit integer sizing and index overflow**: the baseline host wrapper stores the byte size in a signed 32-bit `int` (`int size = Width * Height * sizeof(float)`), which happens to fit at $1.6 \times 10^9\text{ bytes}$ ($< 2.15 \times 10^9$) but would overflow for $W \ge 23{,}171$; the later three variants fix this to `size_t`. All four kernels still compute linear element indices (`row * Width + col`) in 32-bit `int`, which is safe for $4 \times 10^8$ elements but requires `size_t` or `int64_t` for grids exceeding $2^{31} - 1$ elements.
- **Signed/unsigned arithmetic and build hygiene**: `threadIdx.x - F_RADIUS` in the halo-loaded kernel relies on unsigned-to-signed wraparound for `threadIdx.x < 2`, whereas the cached-halo kernel explicitly casts `(int)threadIdx.x` to avoid unsigned underflow bugs. Minor cleanup items across the suite include an implicit `<cmath>` dependency in the baseline file (calling `std::fabs` without `#include <cmath>`), unused `int r` parameters in the tiled kernels/wrappers, and the lack of CUDA API error checks (`cudaGetLastError()`) or warm-up launches before timing.
