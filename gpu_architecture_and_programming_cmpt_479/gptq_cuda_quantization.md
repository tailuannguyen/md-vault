---
title: GPU-Accelerated 4-Bit GPTQ Quantization in CUDA
course: CMPT 479/982
type: project
blog-ready-status: true
published: true
published_url: "https://tailuannguyen.com/posts/gptq-cuda-quantization.html"
published_date: 2026-12-05
slug: gptq-cuda-quantization
publish_target: both
date: 2026-12-04
updated: 2026-12-05
tags:
  - cmpt479
  - cuda/quantization
  - llm/gptq
---

# GPU-Accelerated 4-Bit GPTQ Quantization in CUDA

## Problem and Motivation

Deploying large language models (LLMs) on workstation GPUs with 16 GB of VRAM is bottlenecked by weight storage and memory bandwidth. In FP16, the OPT decoder family spans from ~0.25 GB (OPT-125M) to ~13.3 GB (OPT-6.7B), leaving little headroom for activations or KV caches on a 16 GB card once parameter counts pass a few billion. Weight-only 4-bit post-training quantization (PTQ) compresses weights without retraining:

- **Memory capacity vs. accuracy scaling**: Compressing OPT-6.7B to 4 bits reduces raw weight storage by roughly $4\times$ (to ~3.33 GB), making it smaller than OPT-2.7B in FP16 (~5.30 GB) while achieving substantially lower C4 validation perplexity (12.85 vs. OPT-2.7B's 4-bit 14.58).
- **Bandwidth-bound decoding**: Autoregressive single-token generation executes matrix-vector products ($y = xW + b$) with arithmetic intensity near 1 FLOP/byte in FP16, so cutting weight width from 16 bits to 4 bits shrinks weight storage and memory footprint by $4\times$.

Naive **round-to-nearest (RTN)** quantization maps each row's $[\min, \max]$ range uniformly onto $2^b$ levels and rounds every weight independently. At 4 bits, RTN degrades perplexity sharply for three reasons: (1) it ignores input activation magnitudes, treating high-sensitivity and near-zero input channels identically; (2) a single large outlier weight stretches the per-row step size and collapses resolution for small weights; and (3) independent rounding errors accumulate coherently across thousands of input features in $y = Wx$.

**GPTQ** (Frantar et al., 2022) solves this one-shot by using a second-order activation Hessian to compensate each column's quantization error onto the remaining unquantized columns. However, the standard PyTorch GPTQ implementation faces a major GPU quantization-speed bottleneck: quantizing OPT-6.7B with the reference PyTorch codebase takes **26.1 minutes (1,567.7 s)** on an NVIDIA RTX 2000 Ada Generation (16 GB), dominated by FP32 Hessian outer products (with TF32 disabled) and thousands of tiny per-column PyTorch kernel launches inside the nested GPTQ loop.

This project implements a modular PyTorch + CUDA 4-bit GPTQ quantization system (`MyGPTQ`) featuring pipeline-level Tensor-Core Hessian optimization and custom CUDA quantization kernels (`torch`, `cuda_v0`, `cuda_v1`), targeting exact numerical parity with reference GPTQ across OPT-125M through OPT-6.7B.

---

## Mathematical and Architectural Foundations

### Layer-Wise Reconstruction Objective and Hessian Formulation

For a single linear layer with weight matrix $W \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$ and calibration activations collected over $n$ sequences of length $L$ (here $n = 128$ C4 windows of $L = 2048$ tokens), GPTQ seeks a quantized weight matrix $\widehat{W}$ minimizing the squared layer output error:

$$
\arg\min_{\widehat{W}} \sum_{s=1}^{n} \left\| (W - \widehat{W}) X^{(s)} \right\|_F^2
$$

where $X^{(s)} \in \mathbb{R}^{d_{\text{in}} \times L}$ holds the transposed token activations entering the layer for sample $s$. Because the Frobenius norm decomposes independently across output rows $w_r^\top \in \mathbb{R}^{1 \times d_{\text{in}}}$, every row shares the same input-channel Hessian:

$$
H = \frac{2}{n} \sum_{s=1}^{n} X^{(s)} \left(X^{(s)}\right)^\top \in \mathbb{R}^{d_{\text{in}} \times d_{\text{in}}}
$$

In `src/gptq_core.py`, `GPTQ.add_batch` maintains $H$ online as a running mean over calibration batches of size $n_{\text{batch}}$ (with $n_{\text{batch}} = 1$ per forward hook call in the block driver). Given `nsamples` accumulated so far, the update weights old and new contributions by

$$
\beta = \frac{n_{\text{old}}}{n_{\text{old}} + n_{\text{batch}}}, \qquad \alpha = \frac{2}{n_{\text{old}} + n_{\text{batch}}}, \qquad H \leftarrow \beta H + \alpha \tilde{X}^\top \tilde{X}
$$

where $\tilde{X} \in \mathbb{R}^{(n_{\text{batch}} L) \times d_{\text{in}}}$ is the flattened activation matrix. Note that $H$ is normalized by $n$ (number of calibration windows) rather than $n L$; because every OBS weight update depends only on ratios of entries of $H^{-1}$, any global positive scalar cancels out of the weight updates and scales only the diagnostic reconstruction loss.

### Dampened Cholesky Inverse, OBS Compensation, and Lazy Batching

Before inverting $H$, three numerical conditioning steps are performed in FP32:

1. **Dead-column handling**: Any input channel with $H_{jj} = 0$ (never activated during calibration) is set to $H_{jj} \leftarrow 1$ and its weight column is zeroed ($W_{:, j} \leftarrow 0$) so the Hessian remains nonsingular.
2. **Optional activation-order permutation (`--act-order`, PyTorch path only)**: Permutes columns by descending $\operatorname{diag}(H)$ so high-curvature channels are quantized first while the maximum number of remaining columns are still free to absorb their error; `Q` is unpermuted afterward and `g_idx` maps each original column back to its group.
3. **Diagonal dampening**: Adds $\lambda = \text{percdamp} \cdot \frac{1}{d_{\text{in}}} \sum_{j=1}^{d_{\text{in}}} H_{jj}$ (default $\text{percdamp} = 0.01$) to every diagonal entry of $H$ to guarantee positive definiteness and avoid exploding updates under ill-conditioned activations.

Rather than explicitly updating $H^{-1}$ via a rank-1 Schur complement after every column, GPTQ precomputes the **upper-triangular Cholesky factor** $U$ of $H^{-1}$:

$$
H = L L^\top, \qquad H^{-1} = \operatorname{cholesky\_inverse}(L), \qquad H^{-1} = U^\top U
$$

where $U \in \mathbb{R}^{d_{\text{in}} \times d_{\text{in}}}$ is upper triangular (`torch.linalg.cholesky(H_inv, upper=True)`). By the equivalence between Cholesky factorization and Gaussian elimination, row $q$ of $U$ directly encodes the Schur-complement inverse of the remaining active submatrix $H_{q:, q:}$: its diagonal entry $U_{q, q}$ equals $\sqrt{[(H_{q:, q:})^{-1}]_{0, 0}}$, and the ratio $U_{q, j} / U_{q, q}$ equals $[(H_{q:, q:})^{-1}]_{0, j-q} / [(H_{q:, q:})^{-1}]_{0, 0}$ for all $j \ge q$.

Consequently, quantizing column $q$ for all output rows simultaneously produces the scaled error vector $e_q \in \mathbb{R}^{d_{\text{out}}}$, incremental reconstruction loss, and exact OBS compensation update:

$$
\hat{w}_q = \operatorname{quant}(w_q), \qquad e_q = \frac{w_q - \hat{w}_q}{U_{q, q}}, \qquad \Delta \mathcal{L}_q = \frac{1}{2} \| e_q \|_2^2
$$

$$
W_{:, j} \leftarrow W_{:, j} - e_q \, U_{q, j} \qquad \text{for all } j \ge q
$$

Updating the entire trailing matrix $W_{:, q:}$ after every single column is memory-bandwidth bound because each rank-1 outer product touches all remaining columns of $W$. GPTQ exploits **lazy batching** with block size $B = 128$:

- **In-batch steps**: For columns $q \in [i_1, i_2)$ with $i_2 = \min(i_1 + B, d_{\text{in}})$, apply the column-by-column OBS update only inside the current $B$-column slice $W_{:, i_1:i_2}$ using the upper-triangular diagonal block $U_{i_1:i_2, i_1:i_2}$, while storing each scaled error $e_q$ into column $q - i_1$ of $E_{[i_1:i_2]} \in \mathbb{R}^{d_{\text{out}} \times (i_2 - i_1)}$.
- **Lazy trailing update**: Once all $B$ columns in the batch are quantized, apply their combined compensation to all remaining columns $j \ge i_2$ in a single matrix-matrix multiply:

$$
W_{:, i_2:} \leftarrow W_{:, i_2:} - E_{[i_1:i_2]} \, U_{i_1:i_2, \, i_2:}
$$

Because $W_{:, i_2:}$ is never read while quantizing columns $[i_1, i_2)$, this deferred update is mathematically identical to eager per-column updates while boosting arithmetic intensity by $B\times$.

### Uniform Quantization Grids and Hardware Alignment (`g128`)

For a weight slice $w$ (either an entire output row when `groupsize = -1`, or a 128-column group when `groupsize = 128`) and bitwidth $b$ with $\text{maxq} = 2^b - 1$ ($\text{maxq} = 15$ for 4-bit), `Quantizer.find_params` anchors the interval to include zero:

$$
x_{\min} = \min\!\left(\min(w),\, 0\right), \qquad x_{\max} = \max\!\left(\max(w),\, 0\right)
$$

In symmetric mode (`sym = True`), the range is mirrored around zero: $x_{\max} \leftarrow \max(|x_{\min}|, x_{\max})$, and if $x_{\min} < 0$ then $x_{\min} \leftarrow -x_{\max}$. If an entire slice is zero ($x_{\min} = x_{\max} = 0$), it falls back to $[-1, 1]$ to avoid division by zero. The scale $s$ and zero point $z$ are then:

$$
s = \frac{x_{\max} - x_{\min}}{\text{maxq}}, \qquad z = \begin{cases} \dfrac{\text{maxq} + 1}{2} & \text{if symmetric} \\[6pt] \operatorname{round}\!\left(\dfrac{-x_{\min}}{s}\right) & \text{if asymmetric} \end{cases}
$$

Quantization and dequantization follow:

$$
q = \operatorname{clip}\!\left(\operatorname{round}\!\left(\frac{w}{s}\right) + z,\; 0,\; \text{maxq}\right), \qquad \hat{w} = s \cdot (q - z)
$$

Choosing `groupsize = 128` aligns accuracy with GPU architecture:
- **Accuracy**: Fitting a dedicated $(s, z)$ every 128 weights instead of once per 4,096-column row confines outlier inflation to a local tile, lowering OPT-6.7B 4-bit C4 validation perplexity from **13.18** (`g-1`) to **12.85** (`g128`).
- **GPU alignment**: 128 columns equals exactly one GPTQ lazy batch ($B = 128$) and exactly **4 warps** ($128 / 32 = 4$). Every group's grid is fitted in-place on the error-compensated weights already resident in shared memory, adding negligible overhead.

### 4-Bit Nibble Packing Layout

The 4-bit quantization checkpoint pipeline (`src/quant_common.py`, `csrc/quant_cuda_kernel.cu:unpack_4bit`) packs row-major `[out_features, in_features]` `uint8` codes into `[out_features, in_features // 2]` `uint8` bytes, placing even columns in the high nibble and odd columns in the low nibble: `packed = (codes[:, ::2] << 4) | codes[:, 1::2]` (requiring even `in_features`).

---

## System Architecture and CUDA Implementation

### End-to-End Quantization Pipeline (`src/`)

The quantization driver in `src/quant_common.py` (`quantize_model`) processes an OPT model one transformer decoder block at a time so even OPT-6.7B fits comfortably inside 16 GB of VRAM:

1. **Calibration capture (`capture_block_inputs`)**: Moves token/position embeddings and `blocks[0]` to the GPU, wraps `blocks[0]` in a `Catcher` module that records the 128 C4 calibration inputs (`[128, 2048, hidden_size]`) and raises `ValueError` to short-circuit execution. Passing `--offload-acts` keeps the activation buffer in host RAM (saving $2 \times 128 \times 2048 \times d_{\text{model}} \times 2$ bytes of VRAM).
2. **Block-wise Hessian collection & quantization**: Moves block $i$ to GPU, registers forward hooks on all `nn.Linear` sublayers (`q_proj`, `k_proj`, `v_proj`, `out_proj`, `fc1`, `fc2`) to call `add_batch`, runs `calib_forward`, quantizes each linear sublayer via the selected backend (`torch`, `cuda_v0`, or `cuda_v1`), writes dequantized weights back into the live block, and runs `requant_forward` to propagate quantized activations to block $i+1$.
3. **Packing, serialization, and evaluation**: Replaces decoder `nn.Linear` layers with `QuantizedLinearLayerPacked4`, saves `model.pt` + SHA-256 metadata in `info.json`, and evaluates C4 train (128 windows) and validation (256 windows from the first 1,100 documents of C4 validation shard 0) perplexity in FP32 (`src/eval_ppl.py`, with `--sequential-eval` streaming one block at a time when needed).

Two pipeline-level optimizations in `src/gptq_core.py` delivered major speedups even before custom CUDA kernels:

- **Tensor-Core Hessian accumulation (`torch.addmm`)**: The original GPTQ code cast FP16 activations to FP32, rescaled `H`, and computed an FP32 matrix multiply. Replacing this with a single fused `torch.addmm(self.H, inp.t(), inp, beta=beta, alpha=alpha, out_dtype=torch.float32, out=self.H)` uses FP16 Tensor Cores with FP32 accumulation (exact FP16-to-FP32 products, differing only in summation order), cutting `add_batch` on OPT-1.3B from **40.1 s to 11.2 s** (~3.6× faster) on an RTX 5070 Ti.
- **Removing per-column GPU syncs**: The reference PyTorch loop accumulated `(err ** 2).sum().item() / 2` on every column, forcing a host-device synchronization per column. Keeping `loss` as a 0-D CUDA tensor and calling `.item()` once at the end eliminates those sync stalls.

Timing observability is built directly into the pipeline via `src/profiler.py` (non-blocking CUDA-event pairs per stage, NVTX ranges for Nsight Systems, and Perfetto Chrome-trace JSON export) and `src/benchmarkutils.py` (background 0.1 s VRAM and CPU RSS/VMS sampling with atomic CSV writes).

### Custom 4-Bit CUDA Quantization Kernels (`csrc/quant_cuda_kernel.cu`)

Both `cuda_v0` and `cuda_v1` reuse PyTorch for `hessian_prep` and `cholesky_inv`, then fuse the entire GPTQ column loop (Steps 0–3 across all $\lceil d_{\text{in}} / 128 \rceil$ batches) into a **single CUDA kernel launch per linear layer**. Both kernels are templated on `<bool enable_groups>` with a runtime `bool symmetric` flag, hardcoded `GPTQ_LAZY_BATCH_SIZE = 128`, and `MAXQ_4BIT = 15.0f`. In `csrc/quant_cuda.cpp`, inputs are validated as contiguous FP32 CUDA tensors and `weight` is cloned so callers' tensors remain unmodified.

| Design Dimension | `gptq_quant_4bit_kernel_v0` | `gptq_quant_4bit_kernel_v1` |
|---|---|---|
| **Grid / Block Geometry** | Grid `(n_rows, 1, 1)`, Block `(128, 1, 1)` (1 row/block) | Grid `(ceil(n_rows / 8), 1, 1)`, Block `(128, 8, 1)` = 1,024 threads (8 rows/block), `__launch_bounds__(1024)` |
| **Static Shared Memory** | `2 × 4` floats (32 B) for warp min/max reduction | `batch_weight[8][128]` (4 KiB) + `batch_err[8][128]` (4 KiB) + packed upper-triangle `batch_h_inv[8256]` (32.25 KiB) + `row_scale`/`row_zero` (64 B) + reduction buffers (256 B) $\approx$ **40.56 KiB** |
| **Error Buffer (`err`)** | Global DRAM scratchpad `[n_rows, 128]` allocated per call | Shared memory `batch_err[8][128]` (zero global scratchpad traffic) |
| **Step 0 (Group Grid Fit)** | `block_reduce_min_max` via `__shfl_down_sync` over 128 threads | `block_row_reduce_min_max`; each warp lies within one row because `128 % 32 == 0` |
| **Steps 1–2 (In-Batch)** | Reads/writes global `weight`, `err`, and `h_inv` every column | 100% in shared memory; quantized `batch_weight` is never written back to global memory |
| **Step 3 (Lazy Update)** | 128 threads/row; every row reloads `h_inv` independently from global DRAM | Flat 1,024-thread column sweep with **8-row register tiling** (`float dot_product[8]`); each coalesced `h_inv` load is reused across all 8 rows via shared-memory broadcast of `batch_err[row][k]` |

#### Why `v1` Solves `v0`'s Memory Bottleneck

In `v0`, Step 3 iterates over trailing columns `cur_update_col` with 128 threads per row, and every block (row) independently loads the same `h_inv[batch_col_start + k, cur_update_col]` values from global memory. On large layers such as OPT-6.7B's `16384 × 4096` `fc1` and `4096 × 16384` `fc2` projections, this redundant DRAM traffic makes `v0` **slower than the PyTorch cuBLAS loop** (100.9 s vs. 87.5 s on RTX 2000 Ada).

`v1` eliminates that bottleneck using three GPU architecture techniques (see [[cuda_grids_gpu_architecture_and_scheduling]] and [[gpu_memory_and_performance]]):

1. **Packed upper-triangular `Hinv` in shared memory**: Storing the full $128 \times 128$ diagonal block $U_{i_1:i_2, i_1:i_2}$ in FP32 would take 64 KiB, exceeding the 48 KiB default static shared-memory limit per block. Because $U$ is upper triangular, `v1` packs only the $128 \times 129 / 2 = 8{,}256$ entries (`33,024 B` = 32.25 KiB) via:
   ```cpp
   __device__ __forceinline__ int batch_h_inv_idx(int row, int col) {
       return row * GPTQ_LAZY_BATCH_SIZE - row * (row - 1) / 2 + (col - row);
   }
   ```
   Bringing total static shared memory to 40.56 KiB, safely below 48 KiB on every Volta+ GPU.
2. **Register-file discipline with `__launch_bounds__(1024)`**: With 1,024 threads per block, exceeding 64 registers/thread overflows the 65,536-register SM file and triggers a launch failure (`too many resources requested`). `__launch_bounds__(1024)` constrains `nvcc` to $\le 64$ registers/thread.
3. **8-row register tiling in Step 3**: All 1,024 threads in the block stride flatly across the trailing columns (`cur_update_col`), loading each `h_inv` element once (coalesced across the warp) and updating 8 row accumulators held in registers:
   ```cpp
   for (int cur_update_col = batch_col_start + GPTQ_LAZY_BATCH_SIZE + block_thread_idx;
        cur_update_col < n_cols; cur_update_col += block_thread_count) {
       float dot_product[GPTQ_V1_ROWS_PER_BLOCK] = {};
       for (int k = 0; k < GPTQ_LAZY_BATCH_SIZE; ++k) {
           float h_inv_val = h_inv[n_cols * (batch_col_start + k) + cur_update_col];
   #pragma unroll
           for (int row = 0; row < GPTQ_V1_ROWS_PER_BLOCK; ++row) {
               dot_product[row] += batch_err[row][k] * h_inv_val;
           }
       }
       for (int row = 0; row < block_row_count; ++row) {
           int weight_elem_idx = n_cols * (block_row_start + row) + cur_update_col;
           weight[weight_elem_idx] -= dot_product[row];
       }
   }
   ```

#### IEEE Rounding Parity Under `--use_fast_math`

The extension compiles with `nvcc -O3 --use_fast_math -lineinfo` (`setup_cuda.py`). Under `--use_fast_math`, approximate division caused subtle rounding drift relative to PyTorch—especially on symmetric grids, where the extreme negative weight lands exactly on the $-7.5$ half-way tie (`-x_max / ((2 * x_max) / 15) = -7.5`), causing a 1-ULP difference to flip the code and diverge the rest of the row via error compensation. Both `v0` and `v1` match PyTorch's `tensor * (1 / scalar)` arithmetic and IEEE round-to-nearest-even semantics using device intrinsics:

```cpp
float scale = __fmul_rn(x_max - x_min, 1.0f / MAXQ_4BIT);
float zero = symmetric ? (MAXQ_4BIT + 1.0f) / 2.0f : rintf(__fdiv_rn(-x_min, scale));
// ...
float quantized = clamp(rintf(__fdiv_rn(unquantized, scale)) + zero, 0.0f, MAXQ_4BIT);
```

`v0` and `v1` produce **bit-identical** 4-bit codes across all tested layers and models, and `tests/test_quant_cuda.py` verifies both against `gptq_core.GPTQ` (including odd partial tiles like `(13, 200)` up to `(1024, 4096)`) requiring $< 0.1\%$ relative error in the layer objective $\|(W - Q)X\|_F^2$.

---

## Experimental Results

### Quantization Accuracy Parity (C4 Perplexity, 4-Bit `g128`)

All OPT-125M through OPT-6.7B runs in `results/quant_c4_ppl_local.csv` and `results/quant_timing_local.csv` used identical settings on an **NVIDIA RTX 2000 Ada Generation** (16 GB VRAM, PyTorch `2.14.1+cu132`): 4-bit asymmetric GPTQ, `groupsize = 128`, `nsamples = 128` C4 calibration windows (`seqlen = 2048`, `seed = 0`), `percdamp = 0.01`, `act_order = False`, evaluated on 128 C4 train windows and 256 C4 validation windows. The official GPTQ baseline (`results/original_gptq_performance.csv`) ran on the same RTX 2000 Ada hardware (PyTorch `2.9.1+cu130`, 4-bit `g128`).

| Model | Params | Orig GPTQ C4 Val PPL | MyGPTQ Torch Train / Val PPL | MyGPTQ CUDA v0 Train / Val PPL | MyGPTQ CUDA v1 Train / Val PPL | $\Delta$ Val PPL (v1 vs. Orig) |
|---|---:|---:|---:|---:|---:|---:|
| OPT-125M | 125.2M | 28.00 | 27.24 / 28.08 | 27.16 / 28.01 | 27.16 / 28.01 | +0.01 |
| OPT-350M | 331.2M | 23.93 | 23.00 / 23.99 | 22.98 / 23.96 | 22.98 / 23.96 | +0.03 |
| OPT-1.3B | 1.32B | 16.43 | 15.74 / 16.42 | 15.74 / 16.42 | 15.74 / 16.42 | -0.01 |
| OPT-2.7B | 2.65B | 14.59 | 14.09 / 14.59 | 14.08 / 14.58 | 14.08 / 14.58 | -0.01 |
| OPT-6.7B | 6.66B | 12.85 | 12.38 / 12.86 | 12.38 / 12.85 | 12.38 / 12.85 | 0.00 |

Key accuracy observations:
- `cuda_v0` and `cuda_v1` produce **identical** train and validation perplexity to four decimal places on every model (confirming bit-identical quantization codes).
- Across all five models, CUDA `v1` matches both the MyGPTQ PyTorch reference and the official GPTQ codebase within **$\pm 0.07$** (and within **$\pm 0.03$** of the official GPTQ repo); tiny differences arise solely from FP32 summation order flipping ~0.01–0.03% of weights sitting on rounding midpoints.
- On the RTX 5070 Ti dev runs (4-bit OPT-6.7B), adding `groupsize = 128` improved C4 validation perplexity from **13.18** (`g-1`) to **12.85** (`g128`) for both PyTorch and CUDA `v1`.

### Quantization Runtime and Kernel Speedup (RTX 2000 Ada, 4-Bit `g128`)

The table below reports wall-clock `quantize_model` times (excluding dataset loading, 4-bit packing, and PPL evaluation) and isolated CUDA-event GPU times for the GPTQ column loop (`profile_gptq_loop_gpu_ms` vs. `profile_kernel_gpu_ms`) from the uncontended local sweep (`results/quant_timing_local.csv`) alongside the official GPTQ baseline (`results/original_gptq_performance.csv`).

| Model | Orig GPTQ Wall (s) | Torch Wall (s) | CUDA v0 Wall (s) | CUDA v1 Wall (s) | E2E Speedup (v1 vs. Orig / Torch) | Torch Loop GPU (s) | CUDA v0 Kernel GPU (s) | CUDA v1 Kernel GPU (s) | Kernel Speedup (v1 vs. Torch / v0) | Peak VRAM v1 (GiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| OPT-125M | 50.4 | 18.0 | 10.1 | **9.9** | **5.07×** / 1.82× | 7.75 | 0.72 | **0.33** | **23.2×** / 2.14× | 0.92 |
| OPT-350M | 142.0 | 37.9 | 24.4 | **23.9** | **5.94×** / 1.59× | 15.46 | 1.42 | **1.04** | **14.8×** / 1.36× | 1.30 |
| OPT-1.3B | 399.8 | 113.7 | 93.4 | **87.8** | **4.55×** / 1.29× | 31.14 | 9.73 | **4.71** | **6.61×** / 2.06× | 3.18 |
| OPT-2.7B | 723.5 | 225.2 | 199.6 | **184.1** | **3.93×** / 1.22× | 51.87 | 25.19 | **10.50** | **4.94×** / 2.40× | 4.34 |
| OPT-6.7B | 1,567.7 | 548.9 | 561.2 | **493.0** | **3.18×** / 1.11× | 87.51 | 100.94 | **34.52** | **2.54×** / 2.92× | 8.70 |

### Where GPU Time Goes: Amdahl's Law Breakdown (`CUDA v1`, RTX 2000 Ada)

Because `add_batch` forward hooks are nested inside `calib_forward` in `src/quant_common.py`, the non-overlapping pure calibration forward time is `calib_forward - add_batch`. Decomposing the GPU stage times from `results/quant_timing_local.csv` shows that after `v1`, **the GPTQ quantization kernel is no longer the primary bottleneck**:

| Model (CUDA v1, `g128`) | Pure Forward Passes (`calib_pure + requant`) | Hessian `add_batch` (`torch.addmm`) | Cholesky $H^{-1}$ (`cholesky_inv`) | CUDA v1 Kernel (`kernel`) | Hessian Prep (`hessian_prep`) | Total Profiled GPU (s) |
|---|---:|---:|---:|---:|---:|---:|
| OPT-125M | 5.90 s (62.5%) | 2.00 s (21.2%) | 0.83 s (8.7%) | 0.33 s (3.5%) | 0.38 s (4.0%) | 9.44 |
| OPT-350M | 13.11 s (56.8%) | 7.15 s (31.0%) | 1.71 s (7.4%) | 1.04 s (4.5%) | 0.05 s (0.2%) | 23.06 |
| OPT-1.3B | 41.79 s (49.1%) | 28.43 s (33.4%) | 10.00 s (11.8%) | 4.71 s (5.5%) | 0.15 s (0.2%) | 85.09 |
| OPT-2.7B | 85.35 s (47.7%) | 58.88 s (32.9%) | 23.88 s (13.3%) | 10.50 s (5.9%) | 0.33 s (0.2%) | 178.93 |
| OPT-6.7B | 201.34 s (42.0%) | 157.78 s (32.9%) | 85.07 s (17.7%) | 34.52 s (7.2%) | 0.86 s (0.2%) | 479.56 |

At OPT-6.7B, forward passes (42.0%), Hessian accumulation (32.9%), and Cholesky inversion (17.7%) account for **92.6%** of GPU time, while the CUDA `v1` quantization kernel takes just **7.2%** (34.5 s out of 479.6 s).

### Cross-GPU Scaling: Per-Layer and Whole-Model Benchmarks (RTX 5070 Ti, `sm_120`)

On an NVIDIA RTX 5070 Ti (16 GB VRAM, Blackwell `sm_120`), higher memory bandwidth and SM count amplify `v1`'s kernel speedup even further. Per-layer isolated GPTQ loop times (ms) on OPT-6.7B and OPT-13B linear shapes (`v1` shows identical timing with and without `g128`):

| Layer Shape (`out × in`) | PyTorch Loop (ms) | CUDA v0 (`g-1`) (ms) | CUDA v0 (`g128`) (ms) | CUDA v1 (ms) | Speedup (v1 vs. PyTorch) |
|---|---:|---:|---:|---:|---:|
| `4096 × 4096` | 229 | 46 | 34 | **20** | 11.5× |
| `16384 × 4096` | 228 | 181 | 129 | **76** | 3.0× |
| `4096 × 16384` | 922 | 634 | 515 | **209** | 4.4× |
| `5120 × 5120` | 285* | 98 | 71 | **39** | 7.3× |
| `20480 × 5120` | 293* | 370 | 266 | **144** | 2.0× |
| `5120 × 20480` | 1,146* | 1,305 | 954 | **435** | 2.6× |

*\*Measured in an earlier session against the initial unoptimized `v0`.*

Whole-model RTX 5070 Ti highlights (4-bit, 128 C4 samples):
- **OPT-6.7B GPTQ loop**: **66 s** in PyTorch vs. **11.7 s** in CUDA `v1` (**5.7×** speedup, vs. 2.54× on the 70 W RTX 2000 Ada).
- **OPT-1.3B end-to-end (`g128`, `cuda_v1`)**: Dropped from **61.8 s** (before `torch.addmm`, vs. 87.1 s PyTorch) to **32.7 s** after switching `add_batch` to Tensor-Core `torch.addmm` (15.7 s forward passes, 11.2 s `add_batch`, 2.8 s `cholesky_inv`, **1.4 s** `kernel`, 1.6 s other).

---

## Engineering Takeaways, Trade-offs, and Known Failure Modes

1. **Memory hierarchy beats raw thread parallelism**: Moving the GPTQ loop into a single CUDA kernel (`v0`) eliminated Python launch overhead on small models (10.8× faster than PyTorch on OPT-125M), yet **lost to PyTorch on OPT-6.7B** (100.9 s vs. 87.5 s) because each 1D row block redundantly streamed `h_inv` from global DRAM. Packing only the 32.25 KiB upper triangle into static shared memory and applying 8-row register tiling (`v1`) delivered a **2.9× turnaround** over `v0` on OPT-6.7B.
2. **Profile before micro-tuning (Amdahl's Law)**: Once `v1` shrank the quantization kernel to 3.5–7.2% of total GPU time, further kernel optimization (such as an attempted "all 1,024 threads in Step 2" variant that proved slower due to extra indexing/divergence and remains commented out in `csrc/quant_cuda_kernel.cu`) offered minimal end-to-end return. Replacing the FP32 Hessian matmul with a single FP16→FP32 Tensor-Core `torch.addmm` yielded a far larger end-to-end reduction (OPT-1.3B: 61.8 s → 32.7 s on RTX 5070 Ti). Conversely, profiling rejected calibration batching in `run_block` after testing showed batch size 32 was only ~2% faster because a single 2,048-token window already saturates GPU compute.
3. **Floating-point determinism under `--use_fast_math`**: Fast-math reciprocal approximations broke tie-breaking at symmetric `-7.5` rounding boundaries; explicit IEEE intrinsics (`__fmul_rn`, `__fdiv_rn`) restored exact scale/zero parity with PyTorch, while residual 0.01–0.03% code flips from FP32 summation order remained benign ($\pm 0.02$–$0.03$ PPL).
4. **Known implementation gaps and silent CLI hazards**:
   - **CUDA quantization path is 4-bit only and ignores `--act-order` / `--blocksize`**: `MAXQ_4BIT = 15.0f` and `GPTQ_LAZY_BATCH_SIZE = 128` are compiled constants in `csrc/quant_cuda_kernel.cu`. Passing other bitwidths with `--method cuda_v0`/`cuda_v1` does not raise an error and silently produces 4-bit outputs; `--groupsize` is asserted to be `-1` or `128`, while `--act-order` is silently ignored on CUDA even though it is written to `info.json`.
   - **Unfused 4-bit inference evaluation**: `QuantizedLinearLayerPacked4.forward` (`src/quant_common.py`) currently unpacks and dequantizes 4-bit weights in PyTorch before `F.linear`, leaving a fused W4A16 dequantize+matmul kernel as future work.
   - **Remaining quantization bottlenecks**: The highest-leverage next optimizations for end-to-end quantization are exploiting Hessian symmetry ($H = H^\top$) in `add_batch` (avoiding half the `addmm` work) and sharing the single input Hessian across `q_proj`, `k_proj`, and `v_proj` (cutting attention Hessian computation by $3\times$).
