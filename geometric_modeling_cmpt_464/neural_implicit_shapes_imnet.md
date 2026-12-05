---
title: "Neural Implicit 3D Shape Reconstruction with IM-NET: Supervision, Sampling, and Latent Optimization"
course: CMPT 464/764
type: assignment
blog-ready-status: true
published: true
published_url: "https://tailuannguyen.com/posts/neural-implicit-shapes-imnet.html"
published_date: 2026-12-05
slug: neural-implicit-shapes-imnet
publish_target: blog
date: 2026-10-18
updated: 2026-12-05
tags:
  - cmpt464
  - 3d-geometry
  - neural-implicit
  - im-net
  - sdf
  - pytorch
---

# Neural Implicit 3D Shape Reconstruction with IM-NET: Supervision, Sampling, and Latent Optimization

## Problem and Motivation

Representing 3D geometry for learning and reconstruction faces a fundamental trade-off between explicit and implicit parameterizations. Triangle meshes capture sharp surfaces compactly but struggle with variable topology; dense voxel grids handle arbitrary topology but scale cubically ($O(R^3)$) in memory and quantize fine details. **Neural implicit representations**, popularized by **IM-NET** (Chen & Zhang, CVPR 2019), sidestep both constraints by encoding a 3D shape as a continuous scalar field $f_\theta: \mathbb{R}^3 \to \mathbb{R}$ parameterized by a multilayer perceptron (MLP). The surface is defined implicitly as a level set of $f_\theta$, allowing queries at arbitrary spatial resolution and mesh extraction via Marching Cubes.

However, training a neural implicit field accurately is surprisingly sensitive to three design choices:

1. **Supervision signal and loss**: Regressing binary inside/outside occupancy with mean squared error (MSE) treats the boundary as a hard step function, whereas binary cross-entropy (BCE) on logits or continuous signed distance function (SDF) regression supplies richer gradients near the surface.
2. **Spatial sampling distribution**: Uniformly sampling query points across the bounding volume $[-0.5, 0.5]^3$ wastes most of the supervision budget in empty space far from the surface, starving thin structures—such as chair legs, airplane wings, or a teapot spout—of boundary constraints.
3. **Geometric regularization and latent-space fitting**: Enforcing the Eikonal constraint ($\|\nabla_{\mathbf{x}} f\|_2 = 1$) or optimizing a latent code $\mathbf{z}$ through a frozen pretrained decoder introduces distinct trade-offs between metric regularity, optimization stability, and out-of-distribution generalization.

This study implements a simplified IM-NET pipeline in PyTorch and NVIDIA Kaolin, systematically evaluates six training and inference regimes across six watertight shapes (`chair`, `teapot`, `plane`, `spot`, `blub`, `bob`), and analyzes how supervision, sampling, regularization, and latent optimization affect both geometric and visual fidelity.

---

## Mathematical and Architectural Foundations

### Implicit Field Formulations and Losses

Let $\Omega \subset [-0.4, 0.4]^3$ denote a closed, watertight 3D shape with boundary $\partial\Omega$, embedded inside the query domain $[-0.5, 0.5]^3$. Given a set of query points $\{\mathbf{x}_i\}_{i=1}^N \subset \mathbb{R}^3$, we consider three supervision formulations:

1. **Occupancy Regression (MSE)**: The ground-truth target is the indicator function $o(\mathbf{x}) = \mathbf{1}[\mathbf{x} \in \Omega] \in \{0, 1\}$. The network predicts $\hat{o}(\mathbf{x}) = f_\theta(\mathbf{x})$ with the IM-NET piecewise-linear leaky-clamped activation:

$$
\phi_{\mathrm{IM}}(v) = \max\!\big(\min(v,\; 0.01 v + 0.99),\; 0.01 v\big)
$$

   which behaves as the identity on $[0, 1]$ while preserving a small slope $0.01$ outside $[0, 1]$ to avoid dead gradients. Training minimizes:

$$
L_{\mathrm{MSE}} = \frac{1}{N}\sum_{i=1}^{N}\big(\hat{o}(\mathbf{x}_i) - o(\mathbf{x}_i)\big)^2
$$

   and the reconstructed interior is $\{\mathbf{x} : \hat{o}(\mathbf{x}) > 0.5\}$.

2. **Bernoulli Occupancy Classification (BCE)**: Modeling occupancy as a Bernoulli random variable with probability $p(\mathbf{x}) = \sigma(a(\mathbf{x})) = (1 + e^{-a(\mathbf{x})})^{-1}$ where $a(\mathbf{x}) = f_\theta(\mathbf{x}) \in \mathbb{R}$ is a raw linear logit, the negative log-likelihood is the binary cross-entropy:

$$
L_{\mathrm{BCE}} = -\frac{1}{N}\sum_{i=1}^{N}\Big(o(\mathbf{x}_i)\log \sigma(a(\mathbf{x}_i)) + \big(1 - o(\mathbf{x}_i)\big)\log\big(1 - \sigma(a(\mathbf{x}_i))\big)\Big)
$$

   The predicted interior is $\{\mathbf{x} : a(\mathbf{x}) > 0\}$ (equivalently $p(\mathbf{x}) > 0.5$).

3. **Signed Distance Supervision (SDF MSE)**: The signed distance function assigns negative values inside $\Omega$, positive values outside, and zero on $\partial\Omega$:

$$
s(\mathbf{x}) = \begin{cases} -\min_{\mathbf{y} \in \partial\Omega}\|\mathbf{x} - \mathbf{y}\|_2 & \text{if } \mathbf{x} \in \Omega, \\ +\min_{\mathbf{y} \in \partial\Omega}\|\mathbf{x} - \mathbf{y}\|_2 & \text{if } \mathbf{x} \notin \Omega. \end{cases}
$$

   Using a raw linear output head $\hat{s}(\mathbf{x}) = f_\theta(\mathbf{x})$, the network minimizes $L_{\mathrm{SDF}} = \frac{1}{N}\sum_{i=1}^N (\hat{s}(\mathbf{x}_i) - s(\mathbf{x}_i))^2$, and the surface is extracted at the zero level set $\hat{s}(\mathbf{x}) = 0$.

### Eikonal Regularization

Wherever a true SDF is differentiable, moving a small distance along the direction of steepest ascent changes the signed distance by the same amount, so its spatial gradient has unit Euclidean norm:

$$
\|\nabla_{\mathbf{x}} s(\mathbf{x})\|_2 = 1
$$

At smooth points on $\partial\Omega$, $\nabla_{\mathbf{x}} s(\mathbf{x})$ is the outward unit surface normal. Fitting SDF values at discrete sample points does not automatically constrain how rapidly the learned field varies between samples. The **Eikonal penalty** explicitly regularizes the gradient magnitude over freshly sampled uniform points $\{\tilde{\mathbf{x}}_j\}_{j=1}^{M} \subset [-0.5, 0.5]^3$:

$$
L_{\mathrm{Eikonal}} = \frac{1}{M}\sum_{j=1}^{M}\Big(\|\nabla_{\mathbf{x}} f_\theta(\tilde{\mathbf{x}}_j)\|_2 - 1\Big)^2, \qquad L_{\mathrm{total}} = L_{\mathrm{SDF}} + \lambda L_{\mathrm{Eikonal}}
$$

Note that $L_{\mathrm{Eikonal}}$ constrains only the gradient *magnitude*, not its direction.

### Network Architecture

![Original IM-NET decoder architecture showing concatenation of latent shape code and 3D query coordinates across fully connected layers](assets/neural_implicit_shapes_imnet/imnet_architecture.png)

Two network configurations are used:

- **Per-shape simplified IM-NET** (`z_dim = 0`): A 4-hidden-layer coordinate MLP with widths `[256, 256, 256, 256]`, `LeakyReLU(negative_slope=0.02)` after each hidden `Linear` layer, and a final biased `Linear(256, 1)` output layer. For occupancy MSE, the forward pass applies $\phi_{\mathrm{IM}}$; for BCE and SDF regression, it returns raw linear outputs (`output_format="logit"`).
- **Pretrained conditional IM-NET decoder** (`z_dim = 256`): A deeper 6-hidden-layer MLP with widths `[1024, 1024, 1024, 512, 256, 128]` taking concatenated inputs $[\mathbf{x}, \mathbf{z}] \in \mathbb{R}^{259}$, pretrained on 13 ShapeNet categories (including chairs and airplanes, excluding teapots and animals). At test time, all decoder weights are frozen and a per-shape latent vector $\mathbf{z} \in \mathbb{R}^{256}$ is optimized from $\mathbf{z}_0 = \mathbf{0}$.

### Evaluation Metrics

Every reconstruction is evaluated using three complementary metrics:

1. **Volumetric Intersection over Union (IoU)**:

$$
\operatorname{IoU}(A, B) = \frac{\operatorname{vol}(A \cap B)}{\operatorname{vol}(A \cup B)}
$$

   Approximated via Monte Carlo sampling over $32{,}768$ uniform points in $[-0.5, 0.5]^3$ drawn with an independent evaluation seed.

2. **Symmetric Squared Chamfer Distance (CD)**: Given $4{,}096$ points sampled uniformly by surface area from the extracted mesh ($P$) and ground-truth mesh ($Q$),

$$
\operatorname{CD}(P, Q) = \frac{1}{|P|}\sum_{\mathbf{p} \in P}\min_{\mathbf{q} \in Q}\|\mathbf{p} - \mathbf{q}\|_2^2 + \frac{1}{|Q|}\sum_{\mathbf{q} \in Q}\min_{\mathbf{p} \in P}\|\mathbf{q} - \mathbf{p}\|_2^2
$$

   computed as the sum of both directional mean squared nearest-neighbor distances (without a $1/2$ factor).

3. **Light Field Distance (LFD)**: A multi-view visual similarity metric (Chen et al., 2003) that renders each mesh into orthographic $256 \times 256$ binary silhouettes from 100 viewpoints (10 seeded dodecahedral rig orientations $\times$ 10 antipodal-free camera views). Each silhouette is encoded by 35 normalized Zernike region moments (degrees $1\text{--}10$) and 10 radial Fourier contour descriptors (first 10 non-DC magnitudes normalized by the DC term, computed on 256 arc-length-uniform contour points). LFD searches over all $10 \times 10 \times 60$ rig-orientation and dodecahedral-rotation alignments and returns the minimum total $L_1$ descriptor distance.

**Why LFD complements IoU and Chamfer distance**: A chair missing a single leg can still achieve high IoU (the leg occupies little volume) and low Chamfer distance (most surface points on the seat and backrest match well). In contrast, the missing leg alters the 2D silhouette across multiple viewpoints where it is visible, so LFD penalizes perceptually salient structural omissions that volumetric and global point-cloud averages can obscure.

---

## Implementation Details

### Coordinate MLP and Output Heads (`src/models.py`)

`IMNet` constructs a flat `nn.Sequential` stack from `hidden_dims` and `z_dim`, concatenating per-shape latent codes $\mathbf{z} \in \mathbb{R}^{B \times z_{\mathrm{dim}}}$ with query points $\mathbf{x} \in \mathbb{R}^{B \times N \times 3}$ when conditioned:

```python
input_dim = 3 + z_dim
for hidden_dim in hidden_dims:
    layers.append(nn.Linear(input_dim, hidden_dim, bias=True))
    layers.append(nn.LeakyReLU(negative_slope=0.02))
    input_dim = hidden_dim
layers.append(nn.Linear(input_dim, 1, bias=True))
self.mlp = nn.Sequential(*layers)
```

During evaluation (`src/evaluation.py`), all three heads are mapped to a unified sign convention—positive inside, zero on the surface—so a single Marching Cubes iso-value works across every experiment:
- `target == "sdf"`: negate raw prediction ($-\hat{s}(\mathbf{x})$).
- `output_format == "imnet"`: shift by $0.5$ ($\hat{o}(\mathbf{x}) - 0.5$).
- `output_format == "logit"` (BCE): use raw logit $a(\mathbf{x})$ directly.

### Loss Functions and Second-Order Eikonal Gradients (`src/losses.py`)

`bce_loss` operates on raw logits via `F.binary_cross_entropy_with_logits` for numerical stability. For `eikonal_loss`, differentiating `predicted_sdf` with respect to input coordinates requires `create_graph=True` so that calling `loss.backward()` differentiates through the spatial gradient norm back into the network weights:

```python
def mse_loss(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return torch.mean(torch.square(prediction - target))

def bce_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return F.binary_cross_entropy_with_logits(logits, target, reduction="mean")

def eikonal_loss(predicted_sdf: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
    gradients = torch.autograd.grad(
        outputs=predicted_sdf,
        inputs=points,
        grad_outputs=torch.ones_like(predicted_sdf),
        create_graph=True,
    )[0]
    return (gradients.norm(dim=-1) - 1).square().mean()
```

### Evaluation Metrics and Surface Extraction (`src/metrics.py`, `src/evaluation.py`)

IoU and symmetric squared Chamfer distance are computed per shape before averaging over the batch:

```python
@torch.no_grad()
def iou(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    union = torch.logical_or(prediction, target)
    intersection = torch.logical_and(prediction, target)
    iou_value = intersection.sum(dim=(1, 2)) / union.sum(dim=(1, 2))
    return iou_value.mean()

@torch.no_grad()
def chamfer_distance(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    distances_squared = torch.cdist(prediction, target, p=2).square()
    pred_to_target = distances_squared.amin(dim=2).mean(dim=1)
    target_to_pred = distances_squared.amin(dim=1).mean(dim=1)
    return (pred_to_target + target_to_pred).mean()
```

To extract meshes, the unified field is evaluated on a $128 \times 128 \times 128$ regular grid over $[-0.5, 0.5]^3$, shifted by $+0.5$, and passed to Kaolin's `voxelgrids_to_trianglemeshes(grid, iso_value=0.5)`. Because Kaolin pads the voxel grid with a one-voxel border, extracted vertex coordinates are mapped back to world space via `(vertices - 1) / (128 - 1) - 0.5`. If no grid point satisfies `field > 0`, evaluation records `status = "empty_reconstruction"` and sets Chamfer distance and LFD to `None`.

### Sampling, Optimization, and Freezing the Pretrained Decoder (`src/data.py`, `src/train.py`)

- **Data sampling**: `ShapeDataset` samples $32{,}768$ fixed points per shape on GPU (`seed=0`). Under `uniform` sampling, all points are drawn uniformly from $[-0.5, 0.5]^3$. Under `near_surface` sampling, half ($16{,}384$) are uniform in $[-0.5, 0.5]^3$ and half ($16{,}384$) are sampled uniformly by triangle area on the mesh surface and perturbed by i.i.d. Gaussian noise $\mathcal{N}(0, \sigma^2 I)$ with $\sigma = 0.02$ (unclipped). Ground-truth occupancy uses Kaolin's `check_sign`, and SDF magnitudes use `point_to_mesh_distance`.
- **Training hyperparameters**: Every shape is trained independently for $5{,}000$ Adam steps with learning rate $10^{-3}$ and batch size $4{,}096$ (re-initializing `torch.manual_seed(0)` per shape). For Eikonal regularization, each step draws $4{,}096$ fresh uniform points in $[-0.5, 0.5]^3$ using an isolated CUDA RNG (`seed=100`).
- **Latent optimization**: Calling `model.eval()` alone does not freeze weights. To optimize only $\mathbf{z}$ while keeping the gradient path through the decoder intact, parameters are explicitly frozen before instantiating Adam:

```python
model.requires_grad_(False)
model.eval()
z = torch.zeros(1, 256, device=DEVICE, requires_grad=True)
parameters = [z]
```

All runs were executed on Linux workstations equipped with NVIDIA RTX 2000 Ada GPUs (Python 3.12.3, CUDA 13.0).

---

## Experimental Results and Visuals

### Cross-Method Summary

Arithmetic means across the six shapes (`chair`, `teapot`, `plane`, `spot`, `blub`, `bob`) compare all six regimes on the same $32{,}768$-point training budget and $5{,}000$-step schedule. Because training losses are computed under different targets and sampling distributions, reconstruction quality is compared via IoU ($\uparrow$), Chamfer distance ($\downarrow$), and LFD ($\downarrow$):

| Variant | Target & Loss | Sampling | Mean IoU $\uparrow$ | Mean CD $\downarrow$ | Mean LFD $\downarrow$ |
| :--- | :--- | :--- | :---: | :---: | :---: |
| Occupancy MSE | Occ + MSE | Uniform | 0.828054 | 0.0010113 | 6.782662 |
| Occupancy BCE | Occ + BCE (logits) | Uniform | 0.844840 | 0.0001909 | 4.895655 |
| SDF MSE (Uniform) | SDF + MSE | Uniform | 0.857083 | 0.0001916 | 5.065097 |
| SDF + Eikonal ($\lambda = 10^{-5}$) | SDF + MSE + Eikonal | Uniform | 0.846960 | 0.0002926 | 6.803503 |
| **SDF MSE (Near-Surface)** | **SDF + MSE** | **50% Uniform / 50% $\sigma=0.02$** | **0.929051** | **0.0001526** | **1.991282** |
| Pretrained Decoder Latent Opt | Occ + MSE (frozen decoder) | 50% Uniform / 50% $\sigma=0.02$ | 0.752321 *(n=6)* | 0.0006181 *(n=5)* | 6.169161 *(n=5)* |

*(For latent optimization, `teapot` yields an empty reconstruction with $\text{IoU} = 0$ and undefined CD/LFD; reported mean CD and LFD average over the 5 non-empty shapes.)*

### Per-Shape Results Across Supervision, Regularization, and Sampling

#### 1. Baseline: Occupancy MSE (Uniform Sampling)

| Shape | Final MSE | IoU $\uparrow$ | CD $\downarrow$ | LFD $\downarrow$ |
| :--- | :---: | :---: | :---: | :---: |
| `chair` | 0.0006930 | 0.780180 | 0.0046245 | 13.794218 |
| `teapot` | 0.0022568 | 0.659472 | 0.0006700 | 10.003863 |
| `plane` | 0.0001566 | 0.766393 | 0.0001668 | 7.643167 |
| `spot` | 0.0009946 | 0.943277 | 0.0002403 | 3.544211 |
| `blub` | 0.0004709 | 0.882051 | 0.0001625 | 4.255088 |
| `bob` | 0.0007369 | 0.936947 | 0.0002037 | 1.455425 |
| **Mean** | **0.0008848** | **0.828054** | **0.0010113** | **6.782662** |

![Baseline Occupancy MSE reconstruction of chair showing two missing legs and a detached front leg](assets/neural_implicit_shapes_imnet/chair_occ_mse.png)

![Baseline Occupancy MSE reconstruction of teapot](assets/neural_implicit_shapes_imnet/teapot_occ_mse.png)

![Baseline Occupancy MSE reconstruction of plane](assets/neural_implicit_shapes_imnet/plane_occ_mse.png)

Under uniform occupancy MSE, bulky organic shapes (`spot`, `bob`, `blub`) reconstruct cleanly (IoU $0.88\text{--}0.94$), whereas thin structures suffer badly: `chair` loses two legs completely and detaches a third (CD $0.0046245$, LFD $13.79$), and `teapot` degrades around its thin spout, handle, and lid (IoU $0.6595$).

#### 2. Occupancy BCE (Uniform Sampling)

| Shape | Final BCE | IoU $\uparrow$ | CD $\downarrow$ | LFD $\downarrow$ |
| :--- | :---: | :---: | :---: | :---: |
| `chair` | 0.0062293 | 0.845471 | 0.0001797 | 4.651160 |
| `teapot` | 0.0032958 | 0.679907 | 0.0002359 | 6.549957 |
| `plane` | 0.0011323 | 0.757009 | 0.0001431 | 8.828335 |
| `spot` | 0.0034517 | 0.943562 | 0.0002476 | 4.090229 |
| `blub` | 0.0010786 | 0.897933 | 0.0001542 | 3.954768 |
| `bob` | 0.0009462 | 0.945159 | 0.0001847 | 1.299480 |
| **Mean** | **0.0026890** | **0.844840** | **0.0001909** | **4.895655** |

Switching from occupancy MSE to logit-based BCE drastically recovers thin geometry—cutting `chair` Chamfer distance by $25.7\times$ ($0.0046245 \to 0.0001797$) and LFD by $66\%$ ($13.79 \to 4.65$), while reducing mean CD by $5.3\times$ overall.

#### 3. Signed Distance Supervision (Uniform Sampling)

| Shape | Final SDF MSE | IoU $\uparrow$ | CD $\downarrow$ | LFD $\downarrow$ |
| :--- | :---: | :---: | :---: | :---: |
| `chair` | 0.0000024 | 0.885870 | 0.0001677 | 5.068773 |
| `teapot` | 0.0000044 | 0.633971 | 0.0002912 | 6.032246 |
| `plane` | 0.0000148 | 0.763485 | 0.0001568 | 11.207361 |
| `spot` | 0.0000025 | 0.966862 | 0.0002096 | 3.109722 |
| `blub` | 0.0000014 | 0.949482 | 0.0001326 | 3.953510 |
| `bob` | 0.0000213 | 0.942826 | 0.0001920 | 1.018971 |
| **Mean** | **0.0000078** | **0.857083** | **0.0001916** | **5.065097** |

![Uniform SDF MSE reconstruction of chair recovering all four legs](assets/neural_implicit_shapes_imnet/chair_sdf_uniform.png)

Compared with occupancy MSE, SDF supervision improves all three metrics on `chair`, `spot`, `blub`, and `bob`, lifting mean IoU from $0.8281$ to $0.8571$, mean CD from $0.0010113$ to $0.0001916$, and mean LFD from $6.7827$ to $5.0651$. However, gains are not universal: `teapot` IoU drops ($0.6595 \to 0.6340$) despite better CD and LFD, and `plane` LFD worsens ($7.64 \to 11.21$).

#### 4. SDF Supervision with Eikonal Regularization ($\lambda = 10^{-5}$)

| Shape | Final SDF MSE | Final Eikonal | IoU $\uparrow$ | CD $\downarrow$ | LFD $\downarrow$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `chair` | 0.0000207 | 0.008221 | 0.767619 | 0.0002530 | 8.908310 |
| `teapot` | 0.0000018 | 0.004806 | 0.665871 | 0.0002563 | 4.837981 |
| `plane` | 0.0000023 | 0.004290 | 0.798165 | 0.0007246 | 19.703396 |
| `spot` | 0.0000044 | 0.004317 | 0.962015 | 0.0002144 | 3.377533 |
| `blub` | 0.0000040 | 0.003812 | 0.933333 | 0.0001275 | 2.924335 |
| `bob` | 0.0000045 | 0.002777 | 0.954756 | 0.0001800 | 1.069466 |
| **Mean** | **0.0000063** | **0.004704** | **0.846960** | **0.0002926** | **6.803503** |

![SDF + Eikonal reconstruction of plane showing visual degradation reflected in high LFD](assets/neural_implicit_shapes_imnet/plane_sdf_eikonal.png)

Adding $\lambda = 10^{-5}$ Eikonal regularization improves all three metrics only on `teapot`, worsens all three on `chair` and `spot`, and produces mixed results on `plane`, `blub`, and `bob`. Across all six shapes, every mean metric degrades relative to $\lambda = 0$ (IoU $0.8571 \to 0.8470$, CD $0.0001916 \to 0.0002926$, LFD $5.0651 \to 6.8035$), with `plane` exhibiting a sharp spike in both CD ($0.0007246$) and LFD ($19.70$).

#### 5. SDF Supervision with Near-Surface Sampling ($\sigma = 0.02$)

| Shape | Final SDF MSE | IoU $\uparrow$ | CD $\downarrow$ | LFD $\downarrow$ |
| :--- | :---: | :---: | :---: | :---: |
| `chair` | 0.0000017 | 0.953532 | 0.0001289 | 1.907332 |
| `teapot` | 0.0000059 | 0.791183 | 0.0002137 | 1.985548 |
| `plane` | 0.0000015 | 0.937799 | 0.0000693 | 4.770706 |
| `spot` | 0.0000251 | 0.918965 | 0.0002413 | 1.407508 |
| `blub` | 0.0000020 | 0.985507 | 0.0000992 | 1.455674 |
| `bob` | 0.0000017 | 0.987320 | 0.0001633 | 0.420923 |
| **Mean** | **0.0000063** | **0.929051** | **0.0001526** | **1.991282** |

![Near-surface SDF reconstruction of chair with crisp legs and smooth seat](assets/neural_implicit_shapes_imnet/chair_sdf_near_surface.png)

![Near-surface SDF reconstruction of teapot showing sharp spout and handle](assets/neural_implicit_shapes_imnet/teapot_sdf_near_surface.png)

![Near-surface SDF reconstruction of plane showing clean wings and tail](assets/neural_implicit_shapes_imnet/plane_sdf_near_surface.png)

Reallocating half of the fixed $32{,}768$-point budget to Gaussian-perturbed surface samples ($\sigma = 0.02$) yields the largest improvement across the entire study. Five of six shapes (`chair`, `teapot`, `plane`, `blub`, `bob`) improve in every single metric relative to uniform SDF supervision (`spot` improves strongly in LFD, $3.11 \to 1.41$, while dipping slightly in IoU and CD). Mean IoU jumps to $0.9291$, mean CD drops to $0.0001526$, and mean LFD plunges by $61\%$ from $5.0651$ to $1.9913$.

#### 6. Latent Optimization with a Frozen Pretrained IM-NET Decoder

| Shape | Final Occ MSE | IoU $\uparrow$ | CD $\downarrow$ | LFD $\downarrow$ | Status |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `chair` | 0.0219009 | 0.869176 | 0.0004282 | 5.049736 | `ok` |
| `teapot` | 0.1008077 | 0.000000 | — | — | `empty_reconstruction` |
| `plane` | 0.0229720 | 0.845815 | 0.0019257 | 13.887959 | `ok` |
| `spot` | 0.0415320 | 0.911860 | 0.0003954 | 6.216843 | `ok` |
| `blub` | 0.0306706 | 0.941558 | 0.0001474 | 3.874528 | `ok` |
| `bob` | 0.0263370 | 0.945516 | 0.0001939 | 1.816736 | `ok` |
| **Mean** | **0.0407034** | **0.752321** *(n=6)* | **0.0006181** *(n=5)* | **6.169161** *(n=5)* | — |

![Latent optimization reconstruction of chair showing disconnected floating artifacts near legs](assets/neural_implicit_shapes_imnet/chair_latent_opt.png)

![Latent optimization reconstruction of spot achieving 0.9119 IoU despite animals being excluded from pretraining](assets/neural_implicit_shapes_imnet/spot_latent_opt.png)

![Latent optimization reconstruction of bob achieving 0.9455 IoU despite animals being excluded from pretraining](assets/neural_implicit_shapes_imnet/bob_latent_opt.png)

Optimizing a 256-dimensional latent code $\mathbf{z}$ through the frozen decoder produces recognizable reconstructions for five of the six shapes—including remarkably high IoU on `spot` ($0.9119$), `blub` ($0.9416$), and `bob` ($0.9455$), even though animal categories were absent from the 13-category ShapeNet pretraining set. Conversely, `chair` and `plane` exhibit disconnected floating parts, and `teapot` collapses completely to an empty reconstruction ($\text{IoU} = 0$, final MSE $0.1008$).

---

## Takeaways and Failure Modes

1. **Sample placement dominates loss engineering at fixed sample budgets**: Moving half of the $32{,}768$ training points into a $\sigma = 0.02$ band around $\partial\Omega$ improved mean LFD by $2.5\times$ over uniform SDF supervision and $3.4\times$ over uniform occupancy MSE. Because Marching Cubes extracts the zero level set, dense supervision right across the sign-change boundary directly pins down thin limbs, wings, and handles.
2. **Occupancy MSE under-penalizes thin-structure errors compared to BCE and SDF**: Under uniform occupancy MSE, thin components represent a tiny fraction of sampled points, and small squared errors near $0.5$ can push predictions to the wrong side of the threshold, erasing entire chair legs. Both logit BCE (stronger log-likelihood gradients for misclassified boundary points) and SDF regression (continuous distance cues even at off-surface points) substantially mitigate this failure mode.
3. **Eikonal regularization is not a free lunch under dense SDF supervision**: While Eikonal regularization is critical when supervising an SDF only on the zero level set (e.g., from raw point clouds), adding $L_{\mathrm{Eikonal}}$ with $\lambda = 10^{-5}$ on top of dense ground-truth SDF supervision degraded mean IoU, CD, and LFD. The extra gradient-norm term competes with fitting exact zero-crossings on thin or sharp features (most visibly on `plane` and `chair`), where the true SDF has medial-axis kinks and is not globally smooth.
4. **Latent-space generalization vs. optimization identifiability**: High IoU on unseen organic shapes (`spot`, `blub`, `bob`) shows that the frozen ShapeNet decoder's 256-D latent space spans broader smooth geometry than its 13 training categories—provided target occupancy supervision is available at test time. However, when a single zero-initialized Adam run fails (as on `teapot`, collapsing to `empty_reconstruction`), one cannot distinguish **limited decoder capacity** (the shape lies outside the decoder's representable manifold) from **optimization failure** (getting trapped in a poor local minimum from $\mathbf{z}_0 = \mathbf{0}$). Disentangling the two requires multiple random or prior-sampled initializations, learning-rate schedules, or latent norm regularization.
