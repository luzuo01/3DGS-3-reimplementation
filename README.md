# 3DGS-3 复现实验

本仓库整理了对论文 **Mobile3DGS³: Accelerate Mobile 3DGS Rendering via Gradient-Aware Super-Sampling and Frame Interpolation** 的本地复现实验代码、结果和报告。

复现工作基于公开仓库 `SyouSanGin/Mobile3DGS3`，在其基础上补充了若干评估脚本，用于验证：

- 基础 3DGS 渲染质量；
- Bicubic x4 超采样 baseline；
- InterpNet / GASS-like 学习式超采样；
- minimal LTFI / 插帧实验，包括简单平均、motion warp 和 TinyLTFI 三种方法。

本仓库不包含数据集、checkpoint、TensorBoard 日志、point cloud 等大文件，只保留复现实验所需的脚本、关键 CSV 指标、少量可视化样例和实验报告。

## 仓库结构

```text
scripts/
  render_eval.py              # 导出基础 3DGS 渲染图并计算 PSNR / SSIM
  sr_bicubic_baseline.py      # Bicubic x4 超采样 baseline
  sr_interpnet_eval.py        # InterpNet / GASS-like 超采样评估
  ltfi_minimal.py             # minimal LTFI / 插帧实验

configs/
  garden_local.example.toml   # 不含本机路径的示例配置

results/
  base_3dgs/                  # 基础 3DGS 评估 CSV
  super_sampling/             # Bicubic 和 InterpNet 超采样 CSV
  ltfi/                       # minimal LTFI 插帧实验 CSV

figures/
  super_sampling/             # 超采样可视化样例
  ltfi/                       # 插帧可视化样例

patches/
  windows_cuda_build_fixes.patch
  simple_knn_windows_cuda_fix.patch

docs/
  reproduction_report.md      # 复现实验报告
```

## 实验环境

本次实验在 Windows 本地环境下完成，主要环境如下：

- NVIDIA RTX 4070 Ti SUPER
- PyTorch 2.3.1 + CUDA 12.1
- Visual Studio 2022 Build Tools
- 原 Mobile3DGS3 仓库中的 CUDA 扩展

其中，Windows 下编译 CUDA extension 时对部分 `setup.py` 做了小修改，相关 diff 保存在 `patches/` 目录中。

## 数据集

本次复现实验使用 **Mip-NeRF 360** 数据集中的 **Garden** 场景。

原论文使用的数据集包括：

- Mip-NeRF 360
- Tanks and Temples
- Deep Blending

原论文报告的是多数据集、多场景结果；本仓库记录的是 Garden 单场景局部复现，因此不能直接视为论文完整实验的严格等价复现。

## 使用方式

1. 克隆原始 `SyouSanGin/Mobile3DGS3` 仓库，并按照原仓库要求安装依赖。
2. 如果在 Windows + 较新 Visual Studio 环境下编译 CUDA extension，可参考 `patches/` 中的编译修复。
3. 将 `scripts/` 中的脚本复制到 Mobile3DGS3 项目根目录。
4. 参考 `configs/garden_local.example.toml` 创建本地配置文件。
5. 在原项目中完成基础 3DGS 训练后，使用本仓库脚本复现实验评估。

## 复现结果

### 基础 3DGS

| Split | Views | L1 | PSNR | SSIM |
|---|---:|---:|---:|---:|
| test | 24 | 0.0262 | 27.8418 | 0.8806 |

基础 3DGS 在 Garden 测试视角上能够得到合理的重建质量，说明训练、渲染和评估流程已经跑通。

### 超采样

| 方法 | L1 | PSNR | SSIM | FPS |
|---|---:|---:|---:|---:|
| Bicubic x4 | 0.0213 | 29.3000 | 0.8317 | 17.12 |
| InterpNet / GASS-like | 0.0111 | 34.1222 | 0.9507 | 16.21 |
| Direct HR render | - | - | - | 9.75 |

学习式超采样相比 Bicubic x4 提升明显：

- PSNR 提升约 `+4.82 dB`；
- SSIM 从 `0.8317` 提升到 `0.9507`；
- 相比直接高分辨率渲染，速度约为 `1.66x`。

该结果支持论文中“低分辨率 3DGS 渲染 + 学习式超采样可以改善质量和速度权衡”的核心趋势。

### Minimal LTFI / 插帧

| 方法 | L1 | PSNR | SSIM | FPS |
|---|---:|---:|---:|---:|
| Average baseline | 0.1589 | 14.0430 | 0.1508 | 18147.32 |
| Motion warp | 0.1463 | 14.4485 | 0.1611 | 1085.96 |
| TinyLTFI | 0.1518 | 14.4937 | 0.2361 | 139.61 |

插帧实验中：

- Motion warp 相比简单平均提升约 `+0.41 dB PSNR`；
- TinyLTFI 相比简单平均提升约 `+0.45 dB PSNR`；
- TinyLTFI 的 SSIM 从 `0.1508` 提升到 `0.2361`。

这说明在本地实验设置下，运动补偿和学习式插帧都能改善中间帧预测质量。

## 与论文结果的关系

本仓库复现了论文中的主要技术方向，但不是完整官方复现：

- 超采样部分复现效果较好，学习式方法明显优于 Bicubic；
- 插帧部分是 minimal 版本，因为公开仓库没有提供完整的一键 LTFI 训练入口；
- 本次只使用 Garden 单场景，没有覆盖论文的全部数据集和全部场景；
- 本次没有复现移动端推理和 pipeline-parallel FPS 优化。

因此，本仓库结果主要用于验证论文核心思路和复现流程，而不是复刻论文表格中的最终数值。

详细实验过程、结果分析和与论文表格的对比见：

[docs/reproduction_report.md](docs/reproduction_report.md)

## 注意事项

- 数据集和训练 checkpoint 需要自行准备。
- `configs/garden_local.example.toml` 中的路径是占位符，需要替换成本地路径。
- `patches/` 中的内容主要用于 Windows 编译问题；Linux 环境下不一定需要。
- `ltfi_minimal.py` 是 minimal LTFI 验证脚本，不等同于论文完整 LTFI 实现。
