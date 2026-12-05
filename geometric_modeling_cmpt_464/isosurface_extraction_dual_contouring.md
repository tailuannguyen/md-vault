---
title: "Sharp-Feature Isosurface Extraction: Dual Contouring, Neural Dual Contouring, and FlexiCubes"
course: CMPT 464/764
type: assignment
blog-ready-status: true
published: true
published_url: "https://tailuannguyen.com/posts/isosurface-extraction-dual-contouring.html"
published_date: 2026-12-05
slug: isosurface-extraction-dual-contouring
publish_target: blog
date: 2026-11-16
updated: 2026-12-05
tags:
  - cmpt464
  - geometry/isosurface-extraction
  - geometry/dual-contouring
  - geometry/flexicubes
---

# Sharp-Feature Isosurface Extraction: Dual Contouring, Neural Dual Contouring, and FlexiCubes

## 1. Problem and Motivation

Extracting a triangle mesh from a volumetric signed distance field (SDF) on a regular voxel grid is a core primitive in 3D reconstruction, CAD processing, and neural 3D generation. Classic **Marching Cubes (MC)** classifies each voxel's eight corners as inside or outside and places mesh vertices strictly along sign-changing grid edges. Because vertices cannot leave those grid edges, MC systematically bevels and rounds off sharp creases and corners—a severe limitation on mechanical CAD geometry.

**Dual isosurface methods** invert this primal structure: instead of placing vertices on grid edges and triangles inside voxels, they place vertices *inside* voxels and connect the four voxels sharing each sign-changing grid edge with a quad. Freeing each vertex to move anywhere inside its voxel allows it to snap directly onto a sharp edge or corner.

This note implements and benchmarks five voxel-level isosurface extraction pipelines on a $64^3$ grid in GPU PyTorch:

1. **Exact Dual Contouring (Exact DC)**: Dual Contouring driven by exact ray-triangle Hermite intersections and normals extracted from the reference mesh.
2. **Approximated Dual Contouring (Approx. DC)**: Dual Contouring driven solely by the sampled SDF via linear zero-crossing interpolation and central-difference normals.
3. **Neural Dual Contouring (NDC)**: Replacing the per-voxel Quadratic Error Function (QEF) solver with a local 3D CNN trained on exact-Hermite targets to predict vertex placement from the SDF alone.
4. **Dual Marching Cubes (DMC)**: Dual extraction supporting up to four vertices per voxel via Marching Cubes lookup tables, placing each vertex at the unweighted mean of its edge crossings.
5. **FlexiCubes**: A differentiable extension of DMC that optimizes the SDF, grid vertex deformations, per-cube interpolation weights $(\alpha, \beta, \gamma)$, and differentiable quad splits via gradient descent.

---

## 2. Mathematical and Architectural Foundations

### Grid Conventions

All methods operate on a uniform cubic grid of resolution $G = 64$:

- Grid points $(i, j, k)$ with $0 \le i, j, k \le G$ sit at integer coordinates $(i, j, k)$ in grid units.
- Each voxel (cell) $(i, j, k)$ with $0 \le i, j, k < G$ is the unit cube whose lowest corner is $(i, j, k)$.
- The SDF $s(i, j, k)$ is negative inside the shape; a grid point is classified as inside whenever $s \le 0$.
- A grid edge $[a, i, j, k]$ runs one unit from $(i, j, k)$ along axis $a \in \{0, 1, 2\}$ ($x, y, z$). A surface crossing on that edge sits at $\mathbf{x}_0 + t\,\mathbf{e}_a$ with $t \in [0, 1)$.
- Each cell vertex is parameterized locally as $\mathbf{v}_{\text{cell}} \in [0, 1]^3$, so its grid-space position is $(i, j, k) + \mathbf{v}_{\text{cell}}$.

### Dual Contouring and Regularized QEF Placement

Dual Contouring (Ju et al., 2002) separates topology from geometry:

1. **Topology**: A grid edge crosses the isosurface if its two endpoints have opposite signs. Every interior sign-changing edge is shared by four adjacent cells; connecting those four cell vertices in counter-clockwise order (viewed from the $+a$ endpoint when the start point is inside, and reversed when the start point is outside) yields an outward-facing quad, which is split into two triangles. A cell holds a vertex if and only if its eight corners are not all on the same side of the surface.
2. **Vertex placement via QEF**: Suppose the edges incident to a voxel carry Hermite data $\{(\mathbf{p}_i, \mathbf{n}_i)\}$, where $\mathbf{p}_i \in \mathbb{R}^3$ is a surface crossing point and $\mathbf{n}_i \in \mathbb{R}^3$ is the unit outward normal at $\mathbf{p}_i$. Each pair defines a tangent plane whose signed distance to a candidate vertex $\mathbf{x} \in \mathbb{R}^3$ is $d_i(\mathbf{x}) = \mathbf{n}_i^\top (\mathbf{x} - \mathbf{p}_i)$. Dual Contouring minimizes the **Quadratic Error Function (QEF)**:

$$
E(\mathbf{x}) = \sum_i \left(\mathbf{n}_i^\top (\mathbf{x} - \mathbf{p}_i)\right)^2 = \mathbf{x}^\top A \mathbf{x} - 2\,\mathbf{b}^\top \mathbf{x} + c,
$$

where

$$
A = \sum_i \mathbf{n}_i \mathbf{n}_i^\top, \qquad \mathbf{b} = \sum_i \mathbf{n}_i \left(\mathbf{n}_i^\top \mathbf{p}_i\right), \qquad c = \sum_i \left(\mathbf{n}_i^\top \mathbf{p}_i\right)^2.
$$

Setting $\nabla E(\mathbf{x}) = \mathbf{0}$ yields the $3 \times 3$ linear system $A \mathbf{x} = \mathbf{b}$. On flat or cylindrical patches, the normals $\mathbf{n}_i$ do not span $\mathbb{R}^3$, making $A$ singular or ill-conditioned; even when invertible, noise or shallow angles can push the solution outside the voxel. Following the NDC data-generation formulation (Chen et al., 2022), both failure modes are handled by adding an isotropic Tikhonov pull toward the **mass point** $\bar{\mathbf{p}} = \frac{1}{m}\sum_{i=1}^m \mathbf{p}_i$:

$$
\min_{\mathbf{x}} \; E(\mathbf{x}) + \lambda \|\mathbf{x} - \bar{\mathbf{p}}\|_2^2 \iff (A + \lambda I)\,\mathbf{x} = \mathbf{b} + \lambda \bar{\mathbf{p}}.
$$

Starting from $\lambda = 10^{-3}$, any cell whose solution leaves its unit cube $[i, i+1] \times [j, j+1] \times [k, k+1]$ is re-solved with $\lambda \leftarrow 10\lambda$ for up to 8 rounds. Any cell still outside after 8 rounds falls back to its cell center $(i + 0.5, j + 0.5, k + 0.5)$.

### Approximated Hermite Data from an SDF

When only a sampled SDF is available (no ground-truth mesh for ray-triangle intersections), Hermite data must be estimated directly from the grid:

- **Crossing position**: For an edge from $\mathbf{x}_0$ to $\mathbf{x}_1$ with opposite-sign SDF values $s_0, s_1$, linear interpolation places the zero crossing at

$$
t = \frac{s_0}{s_0 - s_1}, \qquad \mathbf{p} = \mathbf{x}_0 + t\,(\mathbf{x}_1 - \mathbf{x}_0).
$$

- **Normal estimation**: Grid-point gradients $\mathbf{g}(i, j, k)$ are computed by central finite differences (e.g., $g_x(i, j, k) = \frac{1}{2}\big(s(i+1, j, k) - s(i-1, j, k)\big)$), linearly interpolated to the crossing point, and normalized:

$$
\mathbf{n} = \frac{(1 - t)\,\mathbf{g}_0 + t\,\mathbf{g}_1}{\big\|(1 - t)\,\mathbf{g}_0 + t\,\mathbf{g}_1\big\|_2}.
$$

Near a sharp corner, central differences straddle both faces of the crease, averaging their normals and causing the QEF tangent planes to intersect *inside* the corner rather than on the ridge.

![2D Dual Contouring around a sharp corner with exact Hermite data: tangent lines intersect cleanly at the corner](assets/isosurface_extraction_dual_contouring/qef_exact_hermite.png)

![2D Dual Contouring around a sharp corner with approximated Hermite data: averaged finite-difference normals bevel the corner](assets/isosurface_extraction_dual_contouring/qef_approximated_hermite.png)

### Neural Dual Contouring (NDC)

Neural Dual Contouring (Chen et al., 2022) retains the exact sign-change detection and dual quad connectivity of DC, but replaces the QEF solver with a shallow, fully convolutional 3D network that maps a local SDF neighborhood directly to $\widehat{\mathbf{x}}_c \in (0, 1)^3$:

- **Architecture**: The SDF is clamped to $[-2, 2]$ and padded by 3 voxels on every side with the far-outside value $+2.0$. Three $3 \times 3 \times 3$ convolutions (no internal padding, 64 channels) give an exact **$7 \times 7 \times 7$ receptive field**, followed by two $1 \times 1 \times 1$ convolutions (64 channels) with $\text{LeakyReLU}(0.01)$ activations, and a final $1 \times 1 \times 1$ convolution with a $\text{Sigmoid}$ output restricting predictions to $(0, 1)^3$.
- **Training objective**: Let $M$ be the set of active cells (`has_vertex == True`) whose target vertex $\mathbf{x}_c$ is computed via exact-Hermite QEF. The loss is the masked mean squared error over all three coordinates:

$$
L = \frac{1}{3|M|} \sum_{c \in M} \|\widehat{\mathbf{x}}_c - \mathbf{x}_c\|_2^2.
$$

- **Symmetry augmentation**: Because the training set here has only 64 CAD shapes (compared to 4,280 in the original NDC paper), each training step applies a random pose (per-axis stretch in $[0.6, 1.0]$, uniform random 3D rotation via unit quaternion, and sub-voxel shift in $[-0.5, 0.5]$) followed by a random **octahedral + sign symmetry** of the grid: an axis permutation, independent axis flips (reflecting local cell coordinates via $x_a \leftarrow 1 - x_a$), and a $50\%$ sign inversion $s \leftarrow -s$.

### Dual Marching Cubes (DMC) and FlexiCubes

Standard DC places at most one vertex per voxel, which can create non-manifold vertices when multiple disconnected surface sheets pass through a single cell. **Dual Marching Cubes (DMC)** (Nielson, 2004) uses the 256-entry Marching Cubes case table (with ambiguous-face resolution against neighboring cubes) to allocate between 1 and 4 dual vertices per active cube—one per surface patch—each placed at the unweighted mean of its edge crossings.

**FlexiCubes** (Shen et al., 2023) makes DMC differentiable and expressive enough to align with sharp features by adding 21 learnable parameters per cube $(\alpha \in \mathbb{R}^8, \beta \in \mathbb{R}^{12}, \gamma \in \mathbb{R})$ alongside deformable grid-point positions $\mathbf{x}_g + \delta_g$:

- **Bounded weights**: Raw parameters are mapped to $\alpha_k \in (0.01, 1.99)$ and $\beta_e \in (0.01, 1.99)$ via $0.99\tanh(\cdot) + 1$, and $\gamma \in (0.005, 0.995)$ via $0.99\,\sigma(\cdot) + 0.005$. Setting all raw weights to 0 recovers standard DMC ($\alpha = \beta = 1$).
- **$\alpha$-weighted edge crossings**: Scaling the endpoint SDF values shifts each edge crossing continuously along the deformed edge:

$$
\mathbf{u}_e = \frac{\alpha_0 s_0\,\mathbf{x}_1 - \alpha_1 s_1\,\mathbf{x}_0}{\alpha_0 s_0 - \alpha_1 s_1} = \frac{\alpha_1 s_1\,\mathbf{x}_0 - \alpha_0 s_0\,\mathbf{x}_1}{\alpha_1 s_1 - \alpha_0 s_0}.
$$

- **$\beta$-weighted dual vertices**: Each dual vertex is the $\beta$-weighted centroid of its patch's edge crossings:

$$
\mathbf{v} = \frac{\sum_e \beta_e\,\mathbf{u}_e}{\sum_e \beta_e}.
$$

- **Differentiable $\gamma$-guided quad splitting**: For a quad $(\mathbf{v}_0, \mathbf{v}_1, \mathbf{v}_2, \mathbf{v}_3)$ with cube weights $(\gamma_0, \gamma_1, \gamma_2, \gamma_3)$, the final mesh selects diagonal $(0, 2)$ if $\gamma_0 \gamma_2 > \gamma_1 \gamma_3$ and diagonal $(1, 3)$ otherwise. Because this hard branch has zero gradient with respect to $\gamma$, training splits each quad into four triangles around a differentiable center vertex:

$$
\bar{\mathbf{v}} = \frac{\gamma_0 \gamma_2\,\frac{\mathbf{v}_0 + \mathbf{v}_2}{2} + \gamma_1 \gamma_3\,\frac{\mathbf{v}_1 + \mathbf{v}_3}{2}}{\gamma_0 \gamma_2 + \gamma_1 \gamma_3}.
$$

- **Deviation regularizer ($L_{\text{dev}}$)**: To keep dual vertices centered among their unweighted crossings $\mathbf{u}_e^{\text{plain}}$ and prevent degenerate or inverted elements, each `(vertex, edge)` entry incurs:

$$
L_{\text{dev}}(\mathbf{v}, e) = \Big|\, \|\mathbf{v} - \mathbf{u}_e^{\text{plain}}\|_2 - \bar{d}_{\mathbf{v}} \,\Big|, \qquad \bar{d}_{\mathbf{v}} = \frac{1}{|\mathcal{E}(\mathbf{v})|} \sum_{e' \in \mathcal{E}(\mathbf{v})} \|\mathbf{v} - \mathbf{u}_{e'}^{\text{plain}}\|_2.
$$

During per-shape fitting from a random SDF in $[-1, 1]^3$, FlexiCubes optimizes the SDF, grid deformation (`DEFORM_LIMIT` just under half a cell), and raw weights with a composite loss combining SDF MSE on 2,000 uniform + 2,000 noisy near-surface points (weight $2 \times 10^5$), an edge sign-consistency BCE regularizer (weight decaying linearly from $0.2$ to $0.01$ over the first 250 steps), $0.5\,\operatorname{mean}(L_{\text{dev}})$, and $0.1\,L_1$ regularization on the raw $\alpha, \beta$ parameters.

---

## 3. Implementation Details

All three pipelines are implemented in fully batched GPU PyTorch (`src/dual_contouring.py`, `src/neural_dual_contouring.py`, `src/flexicubes.py`) with zero Python loops over grid points, edges, or cells—only loops over the three coordinate axes.

### Vectorized Exact Hermite Extraction and Batched QEF Solver

To extract exact Hermite data without per-edge Python loops, `exact_hermite` projects every triangle onto each of the three axis-aligned planes $(b, c)$ and enumerates only the integer grid lines inside each triangle's 2D bounding box using `torch.repeat_interleave`. A 2D barycentric cross-product test checks whether each grid line hits the triangle; when thin geometry causes multiple triangles to cross the same grid edge, `scatter_reduce(..., reduce="amin")` retains the crossing nearest the edge start:

```python
# src/dual_contouring.py — 2D projected ray-triangle test + nearest-hit reduction
w0 = to_corner1[:, 0] * to_corner2[:, 1] - to_corner1[:, 1] * to_corner2[:, 0]
w1 = to_corner2[:, 0] * to_corner0[:, 1] - to_corner2[:, 1] * to_corner0[:, 0]
w2 = to_corner0[:, 0] * to_corner1[:, 1] - to_corner0[:, 1] * to_corner1[:, 0]
area = w0 + w1 + w2
same_sign = ((w0 >= 0) & (w1 >= 0) & (w2 >= 0)) | ((w0 <= 0) & (w1 <= 0) & (w2 <= 0))
hit = (area != 0) & same_sign

line_position = (w0 * pair_corner0[:, a] + w1 * pair_corner1[:, a] + w2 * pair_corner2[:, a]) / area
# ... compute edge_id and hit_t for hits ...
smallest_t = torch.full(((G + 1) ** 3,), float("inf"), device="cuda")
smallest_t = smallest_t.scatter_reduce(0, edge_id, hit_t, reduce="amin", include_self=True)
nearest = hit_t == smallest_t[edge_id]
```

In `qef_vertices`, every edge crossing contributes to its four surrounding cells via `index_add`, assembling all $G^3$ $3 \times 3$ normal-equation systems simultaneously and solving them in one batched `torch.linalg.solve` call per regularization round:

```python
# src/dual_contouring.py — batched regularized QEF solve with adaptive lambda escalation
vertex_position = cell_corner + 0.5
unsolved = torch.ones(G ** 3, dtype=torch.bool, device="cuda")
identity = torch.eye(3, device="cuda")
regularization = LAMBDA_START  # 1e-3, multiplied by 10 for up to 8 rounds
for attempt in range(LAMBDA_ROUNDS):
    solution = torch.linalg.solve(
        matrix + regularization * identity,
        (rhs + regularization * mass_point).unsqueeze(-1),
    ).squeeze(-1)
    solution_in_cell = ((solution >= cell_corner) & (solution <= cell_corner + 1)).all(dim=-1)
    newly_solved = unsolved & solution_in_cell
    vertex_position[newly_solved] = solution[newly_solved]
    unsolved &= ~solution_in_cell
    regularization *= LAMBDA_GROWTH
```

Sign-change detection (`crossed_edges`) uses `unfold` over three dimensions to count inside corners per $2 \times 2 \times 2$ cell window, and `dual_faces` maps active cells to compact vertex IDs with `torch.cumsum(has_vertex.reshape(-1), dim=0) - 1`.

### NDC Network, Masked Loss, and Grid-Symmetry Augmentation

In `src/neural_dual_contouring.py`, the 3D CNN uses three `kernel_size=3` convolutions followed by two `kernel_size=1` convolutions and a `Sigmoid`-activated `1x1x1` head (`CHANNELS = 64`). A subtle detail in `random_symmetry` is that permuting or flipping grid axes must transform both the spatial axes of `vertex_in_cell` *and* its 3D local coordinate channels:

```python
# src/neural_dual_contouring.py — grid-symmetry augmentation preserving local cell coordinates
permutation = torch.randperm(3).tolist()
sdf = sdf.permute(permutation)
mask = mask.permute(permutation)
vertex_in_cell = vertex_in_cell.permute(permutation + [3])[..., permutation]

for a in range(3):
    if torch.rand(1).item() < 0.5:
        sdf = sdf.flip([a])
        mask = mask.flip([a])
        vertex_in_cell = vertex_in_cell.flip([a])
        vertex_in_cell[..., a] = 1 - vertex_in_cell[..., a]

if torch.rand(1).item() < 0.5:
    sdf = -sdf
```

### FlexiCubes Differentiable Extraction and Deviation Regularizer

In `src/flexicubes.py`, `edge_crossings` and `dual_vertices` operate on flat `(vertex, grid edge)` entry lists produced by `dmc.dual_topology`, accumulating $\beta$-weighted crossings per dual vertex with `index_add`. `quads_to_triangles` switches cleanly between the differentiable 4-triangle fan during optimization and the discrete 2-triangle diagonal selection at inference:

```python
# src/flexicubes.py — differentiable training split vs. discrete inference split
gamma_02 = vertex_gamma[quads[:, 0]] * vertex_gamma[quads[:, 2]]
gamma_13 = vertex_gamma[quads[:, 1]] * vertex_gamma[quads[:, 3]]

if training:
    mid_02 = (vertices[quads[:, 0]] + vertices[quads[:, 2]]) / 2
    mid_13 = (vertices[quads[:, 1]] + vertices[quads[:, 3]]) / 2
    centre = (gamma_02[:, None] * mid_02 + gamma_13[:, None] * mid_13) / (gamma_02 + gamma_13)[:, None]
    centre_id = torch.arange(quads.shape[0], device="cuda") + vertices.shape[0]
    vertices = torch.cat([vertices, centre])
    faces = torch.cat([
        torch.stack([quads[:, c], quads[:, (c + 1) % 4], centre_id], dim=1)
        for c in range(4)
    ])
else:
    split_02 = (gamma_02 > gamma_13)[:, None]
    triangle_pairs = torch.where(split_02, quads[:, [0, 1, 2, 0, 2, 3]], quads[:, [0, 1, 3, 1, 2, 3]])
    faces = triangle_pairs.reshape(-1, 3)
```

Finally, `deviation_loss` computes per-vertex mean distance to the *unweighted* DMC crossings via `index_add` and returns the per-entry absolute deviation `|(distance - mean_distance[entry_vertex])|`.

---

## 4. Experimental Results and Visuals

### Evaluation Protocol

All five methods are evaluated on six sharp-featured CAD meshes from the ABC dataset (`00003173`, `00004857`, `00006462`, `00007496`, `00008714`, `00009943`), scaled to bounding-sphere radius $0.45\,G$ and centered at $G/2 + 0.01$ on a $64^3$ grid (the $+0.01$ offset keeps mesh symmetry planes off exact grid lines). Two bidirectional Chamfer distance metrics are reported in **grid units**:

- **Surface CD**: Mean of exact point-to-mesh distances in both directions over $100{,}000$ uniformly sampled surface points per mesh.
- **Edge CD**: Mean of nearest-neighbor point-cloud distances in both directions over $10{,}000$ points sampled uniformly along sharp mesh edges (edges whose adjacent faces meet at a dihedral angle $> 30^\circ$).

Training and optimization runs were executed on an NVIDIA RTX 2000 Ada workstation:
- **NDC** was trained on 64 ABC training shapes for $10{,}000$ AdamW steps ($\text{lr} = 10^{-4}$, one randomly transformed shape per step, ~40 minutes). Its 100-step average masked MSE decreased from `0.061813` at step 100 to `0.011362` at step 10,000.
- **FlexiCubes** was fitted per shape from a random SDF for $1{,}000$ Adam steps ($\text{lr} = 0.01$), taking $48.1\text{–}77.7\text{ s}$ per shape ($360.4\text{ s}$ total across all six shapes) and driving the unweighted SDF MSE from $\sim 10^{-1}$ down to $2.8 \times 10^{-8}\text{–}7.1 \times 10^{-8}$.

### Quantitative Comparison

All scores below are taken directly from the logged `metrics.json` runs (column means computed before rounding to 4 decimal places):

| Shape | Exact DC Surf. | Exact DC Edge | Approx. DC Surf. | Approx. DC Edge | NDC Surf. | NDC Edge | DMC Surf. | DMC Edge | FlexiCubes Surf. | FlexiCubes Edge |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `00003173` | 0.0023 | 0.0515 | 0.0103 | 0.4965 | 0.0314 | 0.4370 | 0.0288 | 0.7861 | **0.0014** | 0.4471 |
| `00004857` | **0.0014** | 0.0518 | 0.0153 | 0.2666 | 0.0283 | 0.2314 | 0.0497 | 0.4759 | 0.0030 | 0.2623 |
| `00006462` | 0.0040 | 0.0676 | 0.0125 | 0.2059 | 0.0399 | 0.2926 | 0.0648 | 0.6000 | **0.0032** | 0.3509 |
| `00007496` | **0.0025** | 0.0324 | 0.0089 | 0.2579 | 0.0226 | 0.1844 | 0.0299 | 0.4737 | 0.0031 | 0.4430 |
| `00008714` | **0.0025** | 0.0495 | 0.0160 | 0.2811 | 0.0335 | 0.2580 | 0.0533 | 0.5078 | 0.0034 | 0.3214 |
| `00009943` | 0.0043 | 0.0425 | 0.0128 | 0.2757 | 0.0265 | 0.3114 | 0.0400 | 0.4145 | **0.0035** | 0.3842 |
| **Mean** | **0.0028** | **0.0492** | **0.0126** | **0.2973** | **0.0303** | **0.2858** | **0.0444** | **0.5430** | **0.0029** | **0.3682** |

Exact DC, Approx. DC, and NDC share identical dual topology on every shape (4,340–9,796 vertices; 8,704–19,588 faces). DMC matches that vertex count on five of six shapes and allocates 8 extra vertices on `00006462` (4,348 vs. 4,340) where multi-sheet cubes occur. FlexiCubes produces denser adaptive meshes (5,892–11,950 vertices; 11,780–23,876 faces) because optimizing the SDF and grid deformation shifts sign changes across additional grid cells.

### Visual Wireframe Comparisons

Comparing wireframe renders across all five methods on **`00003173`** (an angular bracket with long planar faces and crisp 90° edges) and **`00004857`** (a rectangular plate with a stepped circular bore) makes the geometric trade-offs immediately visible:

#### Shape `00003173` (Angular Bracket)

![Exact DC wireframe of shape 00003173 showing razor-sharp planar edges](assets/isosurface_extraction_dual_contouring/shape_00003173_exact_dc.png)

![Approximated DC wireframe of shape 00003173 showing beveled corners from smoothed finite-difference normals](assets/isosurface_extraction_dual_contouring/shape_00003173_approx_dc.png)

![NDC wireframe of shape 00003173 showing slightly sharper corners than Approx. DC with mild surface waviness](assets/isosurface_extraction_dual_contouring/shape_00003173_ndc.png)

![DMC wireframe of shape 00003173 showing visibly rounded and staircased edges](assets/isosurface_extraction_dual_contouring/shape_00003173_dmc.png)

![FlexiCubes wireframe of shape 00003173 showing tight surface conformance with adaptive irregular triangulation](assets/isosurface_extraction_dual_contouring/shape_00003173_flexicubes.png)

#### Shape `00004857` (Plate with Stepped Circular Bore)

![Exact DC wireframe of shape 00004857 showing clean outer corners and crisp bore rims](assets/isosurface_extraction_dual_contouring/shape_00004857_exact_dc.png)

![Approximated DC wireframe of shape 00004857 showing slight rounding along the outer boundary and inner bore rims](assets/isosurface_extraction_dual_contouring/shape_00004857_approx_dc.png)

![NDC wireframe of shape 00004857 showing improved sharp-edge alignment on corners with slight planar noise](assets/isosurface_extraction_dual_contouring/shape_00004857_ndc.png)

![DMC wireframe of shape 00004857 showing smoothed edges and staircase artifacts around the bore](assets/isosurface_extraction_dual_contouring/shape_00004857_dmc.png)

![FlexiCubes wireframe of shape 00004857 showing high surface fidelity and deformed adaptive triangulation](assets/isosurface_extraction_dual_contouring/shape_00004857_flexicubes.png)

---

## 5. Takeaways and Failure Modes

- **Hermite normal accuracy dominates sharp-feature fidelity**: Exact DC achieves a mean Surface CD of `0.0028` and Edge CD of `0.0492`—roughly $6\times$ better on sharp edges than Approx. DC (`0.2973`) despite using the exact same voxel topology and QEF solver. Central-difference gradients near a crease inevitably blend normals from both sides of the edge, beveling corners.
- **Data-regime trade-off in NDC vs. Approx. DC**: Operating on the exact same SDF input, NDC achieves a slightly lower mean Edge CD (`0.2858` vs. `0.2973`), outperforming Approx. DC on four of six shapes (`00003173`, `00004857`, `00007496`, `00008714`) and losing on `00006462` and `00009943`. However, NDC has higher Surface CD on *all* six shapes (`0.0303` vs. `0.0126`). Because the 3D CNN was trained on only 64 shapes rather than the 4,280 shapes used in the original NDC paper, it learns useful local corner priors that recover some sharpness, but introduces small per-voxel positional noise on flat patches where analytical linear interpolation is already accurate.
- **FlexiCubes closes the surface-accuracy gap without Hermite data**: Plain DMC performs worst overall (`0.0444` Surface CD, `0.5430` Edge CD) because unweighted crossing centroids cannot reach sharp ridges. Optimizing FlexiCubes' SDF, grid deformations, and $(\alpha, \beta, \gamma)$ weights reduces Surface CD by over $15\times$ to `0.0029`—matching Exact DC (`0.0028`) and even beating it on three shapes (`00003173`, `00006462`, `00009943`). Its Edge CD (`0.3682`) improves substantially over DMC (`0.5430`) but remains behind Exact DC (`0.0492`) and Approx. DC (`0.2973`), because the fitting objective supervises sampled SDF values rather than explicit sharp-edge normals, leaving occasional irregular triangles or notches along creases.
- **Practical numerical edge cases**:
  - *Thin features in ray-triangle intersection*: Multiple triangles can intersect a single grid edge when geometry is thinner than one voxel, or when a grid line grazes a shared triangle edge. Using `scatter_reduce(..., reduce="amin")` deterministically selects the crossing closest to the edge start without race conditions.
  - *Degenerate QEF systems*: Unregularized QEF fails on flat planes where $\operatorname{rank}(A) = 1$; escalating $\lambda$ geometrically ($10^{-3} \to 10^4$) keeps vertices inside their cells while preserving sharp creases where $\operatorname{rank}(A) \ge 2$.
  - *Collapsed triangles in differentiable SDF fitting*: During FlexiCubes optimization, zero-area triangles cause `kaolin`'s point-to-mesh distance backward pass to emit `NaN` gradients; filtering triangles by nonzero edge cross product and adding $+10^{-10}$ inside $\sqrt{\cdot}$ stabilizes optimization.
