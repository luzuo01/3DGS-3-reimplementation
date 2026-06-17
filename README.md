# 3DGS-3 Reimplementation

This repository contains a local reimplementation record for **Mobile3DGS³: Accelerate Mobile 3DGS Rendering via Gradient-Aware Super-Sampling and Frame Interpolation**.

The code is based on the public repository `SyouSanGin/Mobile3DGS3` and adds small evaluation/reproduction scripts for:

- base 3DGS rendering evaluation,
- bicubic x4 super-sampling baseline,
- InterpNet / GASS-like super-sampling evaluation,
- a minimal LTFI/frame-interpolation experiment with average, motion-warp, and TinyLTFI baselines.

Large files such as datasets, checkpoints, TensorBoard logs, and point clouds are intentionally not included.

## Repository Layout

```text
scripts/
  render_eval.py              # Export base 3DGS renders and PSNR/SSIM metrics
  sr_bicubic_baseline.py      # Bicubic x4 super-sampling baseline
  sr_interpnet_eval.py        # InterpNet/GASS-like super-sampling evaluation
  ltfi_minimal.py             # Minimal LTFI/frame interpolation experiment

configs/
  garden_local.example.toml   # Example config without local machine paths

results/
  base_3dgs/                  # CSV metrics for base 3DGS evaluation
  super_sampling/             # CSV metrics for bicubic and InterpNet/GASS-like SR
  ltfi/                       # CSV metrics for minimal LTFI experiment

figures/
  super_sampling/             # One visual comparison sample
  ltfi/                       # One visual comparison sample

patches/
  windows_cuda_build_fixes.patch
  simple_knn_windows_cuda_fix.patch

docs/
  reproduction_report.md
```

## Environment

The experiments were run on Windows with:

- NVIDIA RTX 4070 Ti SUPER
- PyTorch 2.3.1 + CUDA 12.1
- Visual Studio 2022 Build Tools
- CUDA extensions from the original Mobile3DGS3 repository

## Dataset

The reproduced experiments use the **Garden** scene from **Mip-NeRF 360**.

The original paper evaluates on Mip-NeRF 360, Tanks and Temples, and Deep Blending. This repository reports a single-scene reproduction, not a full multi-dataset reproduction.

## How to Use

1. Clone the original `SyouSanGin/Mobile3DGS3` repository and install its dependencies.
2. Apply the optional Windows/CUDA build patches in `patches/` if compiling on Windows with a newer Visual Studio toolchain.
3. Copy the scripts in `scripts/` into the root of the Mobile3DGS3 codebase.
4. Create a local config based on `configs/garden_local.example.toml`.
5. Run base 3DGS training in the original project, then use the added scripts to reproduce the evaluation tables in `results/`.

## Main Results

### Base 3DGS

| Split | Views | L1 | PSNR | SSIM |
|---|---:|---:|---:|---:|
| test | 24 | 0.0262 | 27.8418 | 0.8806 |

### Super Sampling

| Method | L1 | PSNR | SSIM | FPS |
|---|---:|---:|---:|---:|
| Bicubic x4 | 0.0213 | 29.3000 | 0.8317 | 17.12 |
| InterpNet / GASS-like | 0.0111 | 34.1222 | 0.9507 | 16.21 |
| Direct HR render | - | - | - | 9.75 |

### Minimal LTFI / Frame Interpolation

| Method | L1 | PSNR | SSIM | FPS |
|---|---:|---:|---:|---:|
| Average baseline | 0.1589 | 14.0430 | 0.1508 | 18147.32 |
| Motion warp | 0.1463 | 14.4485 | 0.1611 | 1085.96 |
| TinyLTFI | 0.1518 | 14.4937 | 0.2361 | 139.61 |

## Notes

The super-sampling reproduction follows the direction of the paper and shows a clear improvement over bicubic interpolation. The LTFI part is a minimal local reproduction because the public repository does not provide a complete official LTFI training entry point. It verifies the direction of motion compensation and learned interpolation, but it is not an exact reproduction of the full paper LTFI module.

For details and comparison with the paper tables, see [docs/reproduction_report.md](docs/reproduction_report.md).
