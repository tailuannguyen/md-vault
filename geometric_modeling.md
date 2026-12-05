# Geometric modeling in computer graphics

CMPT 464/764

## Course overview

Geometric modeling in computer graphics studies the representation, acquisition, processing, analysis, and synthesis of 3D shapes across both classical geometric algorithms and learning-based methods.

It spans implicit functions, parametric primitives, meshes and subdivision, point clouds, voxels, surface reconstruction, shape segmentation and correspondence, 3D generative modeling, and geometry for fabrication.

## Course topics

- 3D shape representations: implicit functions, parametric primitives, subdivision meshes, point clouds, voxels, and structured/neural representations.
- Representation learning and neural implicit fields for 3D shapes.
- Classical and neural surface reconstruction and isosurface extraction.
- Shape analysis: segmentation and correspondence.
- 3D generative modeling and creative shape synthesis.
- Geometry processing for 3D printing and fabrication.

## Assignments and projects

- [Neural implicit 3D shape reconstruction with IM-NET: supervision, sampling, and latent optimization](geometric_modeling_cmpt_464/neural_implicit_shapes_imnet.md): PyTorch/Kaolin implementation and ablation of IM-NET neural implicit 3D shape reconstruction across occupancy MSE/BCE, signed distance supervision, Eikonal regularization, near-surface sampling, and frozen pretrained decoder latent optimization, evaluated via IoU, Chamfer distance, and Light Field Distance.
- [Sharp-feature isosurface extraction: Dual Contouring, Neural Dual Contouring, and FlexiCubes](geometric_modeling_cmpt_464/isosurface_extraction_dual_contouring.md): vectorized GPU PyTorch implementations and $64^3$ CAD benchmarks of Dual Contouring (exact vs. SDF-approximated Hermite QEF), Neural Dual Contouring (3D CNN with grid-symmetry augmentation), Dual Marching Cubes, and differentiable FlexiCubes mesh fitting.
