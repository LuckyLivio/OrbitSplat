# OrbitSplat — 本地几何重建实验工作台

macOS 本地视频抽帧、几何重建和 Gaussian Splatting 实验工具。

## 当前实现状态

基础提交已推送到 GitHub；后续工作在本地继续。项目虚拟环境、VGGT kitchen 样例帧、模型部分下载和官方上游 checkout 均保留在本机，并由 `.gitignore` 排除，不应提交或推送。样例来源为 Meta VGGT 官方仓库 `examples/kitchen/images/`，上游版本 `a288dd0f14786c93483e45524328726ab7b1b4ce`。

- Python 3.11.9 arm64；项目 venv：PyTorch 2.15.0、torchvision 0.29.2、NumPy 1.26.4、OpenCV 4.11.0；MPS built/available。尚不代表 VGGT 模型已在 MPS 成功推理。
- 官方 VGGT 1B 权重约 4.8 GiB；本地 `weights/vggt-1b-model.pt` 仅为未完成下载的部分文件，不可加载。不要复制、改名或当作有效检查点使用。需要基于 Hugging Face 官方仓库的完整性/校验元信息检查后，才可运行真实推理。
- Official OpenSplat source checkout: `.upstream/opensplat`, revision `2b90bb46088b9a7e3ca298e5ea64193f9b48c1a4`. Build has not run: this machine does not have the `cmake` executable on `PATH` (both initial configure attempts exited 127). Xcode additionally reports the Metal Toolchain component is missing. No OpenSplat trainer or Gaussian artifact has been produced; a public COLMAP reconstruction, trainer input verification, and ordinary-SfM short training remain unverified.
- The user-defined A/B protocol samples outside the trainer from one VGGT point pool: uniformly random N points for A; confidence-weighted N for B. Keep camera/image/intrinsic/extrinsic metadata and all retained point IDs/observations consistent. No confidence map, sampled subsets, or A/B runs exist yet.

## Starting the local workbench

With dependencies in the existing `.venv`, launch from this project directory:

```bash
.venv/bin/python server.py
```

Open `http://127.0.0.1:8766`. The app uses only the loopback interface. Select **Kitchen · 官方样例** to inspect included source images, or **导入视频** for a local MOV/MP4 (max 512 MiB). FFmpeg auto-rotation is enabled; frames are sampled at at most one per second, capped at 120, and actual PTS values from FFmpeg `showinfo` are displayed when available. Uploaded videos, frames, probe metadata and decode logs stay under ignored `data/videos/` and `data/derived/`. UI/HTTP smoke checks are verified; a real iPhone MOV has not yet been supplied or checked.

## 远端状态

用户确认仓库可见性保持当前 Public，并授权提交和推送。基础提交 `503c5eb20cdca5f89e5a6dce4c671c32d19ac459` 已存在于远端 `main`；本地新增实现和数据需另行提交，权重、视频、缓存、虚拟环境及上游副本仍应忽略。

## 未完成

本地网页工作台、MOV/MP4 解码和方向处理、点云/相机轨迹查看、真实 SfM 场景导入与 OpenSplat 输入点集验证、Gaussian 产物、VGGT 真实推理、留出视角评测及浏览器验收均未完成。不得把文件存在、MPS 可用或合成输入称为模型推理成功。
