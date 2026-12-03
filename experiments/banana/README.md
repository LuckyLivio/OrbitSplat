# Banana 场景的 Mac 本机训练与留出测试

2026-12-03 在 MacBook Pro M1 Pro 上使用 OpenSplat `2b90bb46088b9a7e3ca298e5ea64193f9b48c1a4`、项目虚拟环境中的 LibTorch 2.15.0 和 Homebrew OpenCV 5.1.0 完成了 MPS 基线。沿用 `data/derived/banana-opensplat` 中的原始导出，训练、验证、测试各 10、2、2 个视角，图像为 320 × 213。三个分组复用由训练视角三角化得到的 598 个点，初始化 PLY 的 SHA-256 为 `39719b8fa7e7c932a6873e4c561e1e833e46752aa2d1671107170ea97a7dec9a`。留出视角使用已有参考位姿。

## 在项目根目录复现

使用本机现有的 `.upstream/opensplat`、`.venv` 和准备好的输入。构建命令检查上游版本，应用评估与 MPS 修复补丁，再用原 Release 配置构建。运行器在每次启动前核对已导出图片、相机和训练点的哈希，并为原生子进程设置 Torch 的动态库目录。每次运行使用新的输出目录。

```bash
bash scripts/build_opensplat_mac.sh
.venv/bin/python experiments/banana/run_baseline.py --smoke --output outputs/repro-mps-step1
.venv/bin/python experiments/banana/run_baseline.py --output outputs/repro-mps-baseline
```

本机 CPU 后备可使用以下命令做首步验收。给上面的完整基线命令加 `--cpu` 并指定新输出目录即可在 CPU 开启独立实验。本次报告的两组 200 步训练和留出结果均来自 MPS。

```bash
.venv/bin/python experiments/banana/run_baseline.py --cpu --smoke --output outputs/repro-cpu-step1
```

首步验收在相同训练输入上分别保存第 0、1 步 PLY，检查点数、字段、所有参数的有限性及逐高斯变化。基线运行保留原生命令、工作目录、显式环境覆盖、二进制哈希、逐步 loss、模型、耗时、选优记录和逐图指标。图像对照文件左侧是真值，右侧是渲染。

## 原生故障和对照

两次历史调用的工作目录均为项目根目录。首个候选的原生调用如下。两次调用仅输出目录名和显式动态库路径设置有差异。

```bash
# 历史 v3 命令，仅用于说明故障现场
DYLD_LIBRARY_PATH="$PWD/.venv/lib/python3.11/site-packages/torch/lib" \
  "$PWD/.upstream/opensplat/build/opensplat" "$PWD/data/derived/banana-opensplat/train" \
  --num-iters 200 --num-downscales 0 --sh-degree 1 --densify-from 201 \
  --densify-until 201 --no-edge-guidance --no-masks --ssim-weight 0.0 \
  -o "$PWD/outputs/banana-baseline-v3/ssim-0/model.ply"
```

- **11:52，SIGABRT。** v2 的命令行没有显式设置环境变量，输出位于 `banana-baseline-v2`。stderr 为 `OMP: Error #15: Initializing libomp.dylib, but found libomp.dylib already initialized.` 故障栈经过 `__kmp_register_library_startup` 和 `autoScaleAndCenterPoses`。两份运行库分别来自 Homebrew 的 `libomp/23.1.7/lib` 和项目的 `torch/lib`。
- **11:54，SIGTRAP。** v3 显式设置了上例的 `DYLD_LIBRARY_PATH`。原 Release 二进制在 LLDB 中复现于线程 9，调用顺序为 `RasterizeGaussians::backward → rasterize_backward_tensor +1776 → at::mps::MPSHooks::getCommandBuffer() → _dispatch_assert_queue_fail`。统一日志写明 `Block was expected to execute on queue [metal gpu stream …]`。stdout 最后一行是 `Preprocessing images 10/10`，单独捕获的 stderr 为空。LLDB 记录的 `libtorch_cpu.dylib` 与唯一的 `libomp.dylib` 均来自项目 `.venv/lib/python3.11/site-packages/torch/lib`。历史父进程的完整继承环境无快照。
- **首个项目栈帧。** 固定版本的 `rasterizer/gsplat-metal/gsplat_metal.mm:889` 在 autograd 线程读取了一次未使用的 command buffer。删去 RGB 与多通道反向路径的这两次多余读取后，真正编码 kernel 的调用仍在原有 MPS 串行队列内获取缓冲区。同一输入上 MPS 首步 loss 为 0.282994，CPU 为 0.283025。两者均有 577/598 个高斯更新，opacity logit 最大变化为 0.0250001。
- **验证渲染。** 重新加载首步模型后，原验证程序在 `Model::forward` 抛出 `can't retain_grad on Tensor that has requires_grad=False`。投影张量现在仅在需要梯度时调用 `retain_grad()`。同一模型、同一对验证视角随后成功渲染。

## 基线结果

两个候选均用 Adam 训练 200 步，固定 598 个高斯、单尺度、无掩码。优化对象为中心、对数尺度、四元数、不透明度 logit 和球谐颜色。配置的 SH 上限为 1，默认每 1000 步升一阶，因此本次只有 DC 颜色参与成像。两个候选分别使用 L1 和 `0.8 × L1 + 0.2 × (1 − SSIM)`。每组均记录了连续 200 条有限 loss，终点模型均含 598 个高斯且所有参数有限。

| 训练 SSIM 权重 | 第 1 步 loss | 第 200 步 loss | 训练耗时 | 两张验证图平均 PSNR | 平均 SSIM |
|---:|---:|---:|---:|---:|---:|
| 0 | 0.282994 | 0.0760766 | 1.64 s | 20.4778 dB | 0.259086 |
| 0.2 | 0.386577 | 0.196784 | 2.14 s | 20.7665 dB | 0.267713 |

按 frame_00004、frame_00013 的平均 PSNR 选择权重 0.2。先保存 `selection.json`，再对赢家做一次测试渲染。测试渲染进程耗时 0.43 s。耗时含原生子进程启动及 I/O。

| 测试视角 | PSNR | SSIM |
|---|---:|---:|
| frame_00008 | 20.8681 dB | 0.329317 |
| frame_00015 | 18.4636 dB | 0.203544 |
| 逐图算术平均 | **19.6658 dB** | **0.266431** |

PSNR 使用整张 8 位 RGB 图像、数据范围 1。SSIM 按通道计算，使用 11 × 11、σ = 1.5 的高斯窗，平均时裁掉四边各 5 像素。两轮验证和一次测试的六对图像均经独立重算，保存的真值与对应输入逐像素一致。此结果覆盖单个场景、两个留出视角。

本机完整基线位于 `outputs/banana-baseline-m1pro/`，选中的模型为 `ssim-0.2/model.ply`。原始 LLDB 记录、stdout、stderr 与首步参数核验位于 `outputs/mac-native-diagnosis/`。Git 发布内容包含源码补丁、运行程序、输入校验值和本页汇总。
