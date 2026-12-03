# OrbitSplat — 本地几何重建实验工作台

macOS 本地视频抽帧、几何重建和 Gaussian Splatting 实验工具。

## 当前实现状态

基础提交已推送到 GitHub；后续工作在本地继续。项目虚拟环境、VGGT kitchen 样例帧、模型权重和官方上游 checkout 均保留在本机，并由 `.gitignore` 排除，不应提交或推送。样例来源为 Meta VGGT 官方仓库 `examples/kitchen/images/`，上游版本 `a288dd0f14786c93483e45524328726ab7b1b4ce`。

- Python 3.11.9 arm64；项目 venv：PyTorch 2.15.0、torchvision 0.29.2、NumPy 1.26.4、OpenCV 4.11.0；MPS 已实际用于 VGGT 推理和 OpenSplat 训练。
- 官方 VGGT-1B 权重已通过字节数和 SHA-256 校验。在 M1 Pro 上对固定的十张 Banana 训练图进行联合推理，得到相机和带颜色、置信度的深度反投影点。
- OpenSplat 已在 M1 Pro 上以 MPS 完成 Banana 场景的两组 200 步训练和两张留出图的评测，CPU 首步更新已验证。选中模型的测试平均 PSNR 为 19.6658 dB，SSIM 为 0.266431。[复现命令、崩溃定位和逐图结果](experiments/banana/README.md)
- 在同一 VGGT 点池上对比均匀与置信度加权采样，各取 598 个点。三个配对种子的两张留出图上，加权采样平均高 0.1605 dB PSNR、0.002550 SSIM。[初始化对比、逐视角结果及复现命令](experiments/banana/initialization.md)

## Starting the local workbench

With dependencies in the existing `.venv`, launch from this project directory:

```bash
.venv/bin/python server.py
```

Open `http://127.0.0.1:8766`. The app uses only the loopback interface. Select **Kitchen · 官方样例** to inspect included source images, or **导入视频** for a local MOV/MP4 (max 512 MiB). FFmpeg auto-rotation is enabled; frames are sampled at at most one per second, capped at 120, and actual PTS values from FFmpeg `showinfo` are displayed when available. Uploaded videos, frames, probe metadata and decode logs stay under ignored `data/videos/` and `data/derived/`. UI/HTTP smoke checks are verified; a real iPhone MOV has not yet been supplied or checked.

## 远端状态

用户确认仓库可见性保持当前 Public，并授权提交和推送。基础提交 `503c5eb20cdca5f89e5a6dce4c671c32d19ac459` 已存在于远端 `main`；本地新增实现和数据需另行提交，权重、视频、缓存、虚拟环境及上游副本仍应忽略。

## 未完成

本地网页工作台、MOV/MP4 解码和方向处理、点云/相机轨迹查看、真实 SfM 场景导入与 OpenSplat 输入点集验证、完整浏览器验收仍待完成。不得把文件存在、MPS 可用或合成输入称为模型推理成功。
