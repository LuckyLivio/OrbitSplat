# OrbitSplat

在 Apple Silicon Mac 上，把围绕静止物体拍摄的 MOV 或 MP4 拖进工作台，点击「开始重建」。训练完成后，页面会从一个已注册的真实相机视角打开本次生成的 Gaussian PLY。拖动旋转，滚轮缩放，点「复位视角」回到拍摄机位。首页的「最近场景」可重新打开本机结果。

[打开本机工作台](http://127.0.0.1:8766/) · [查看初始化对比](http://127.0.0.1:8766/#compare)

## 启动 Mac 工作台

在本机项目根目录运行以下命令。服务只监听回环地址，同时提供静态资源和 API。已运行时可直接打开上面的地址。输入视频、数据库、模型和验收截图都留在本机。

```sh
.venv/bin/python -u server.py
```

在新 Mac 上复现视频工作流需要原生 arm64 Python 3.11、FFmpeg/ffprobe 和 Brush。下面是本轮使用的 PyCOLMAP、NumPy、OpenCV 与 Brush 版本。此机实际使用 FFmpeg 9.1。相机估计使用 COLMAP 官方 Python 绑定的 CPU SIFT、序列匹配、增量建图和去畸变。原有 Homebrew COLMAP 3.11.1_2 可执行文件因缺少 libglog.1 无法启动。

```sh
brew install ffmpeg python@3.11
python3.11 -m venv .venv
.venv/bin/python -m pip install 'numpy==1.26.4' 'opencv-python==4.11.0.86' 'pycolmap==4.1.1'
mkdir -p .upstream/brush
(
  cd .upstream/brush
  archive=brush-app-aarch64-apple-darwin.tar.xz
  curl -fL --retry 3 -o "$archive" "https://github.com/ArthurBrussee/brush/releases/download/v0.3.0/$archive"
  echo "65b2631398c839be3c1d4d7160fe2326389dec87830aac0710985e6690a1048c  $archive" | shasum -a 256 -c - &&
    tar -xf "$archive"
)
.upstream/brush/brush-app-aarch64-apple-darwin/brush_app --version
.venv/bin/python -u server.py
```

也可通过环境变量 `ORBITSPLAT_BRUSH` 指定兼容此命令行的 Brush 可执行文件。Banana 研究实验另行使用已打补丁的 OpenSplat、LibTorch/MPS 与 VGGT，见下文。

## 从视频到模型

| 阶段 | 实际行为 |
| --- | --- |
| 导入 | 将源文件流式写入独立场景，用 ffprobe 读时长、画幅和旋转信息，用 FFmpeg 生成缩略图。点击开始后启动独立训练进程。 |
| 选帧 | 按时间覆盖整段视频，目标采样率至多 10 FPS，总数至多 90 帧，长边至多 960 像素。遇变帧率停顿产生的重复画面，按源帧序号重采样并去除相邻重复帧。识别 iPhone 方向及 HDR 传递函数。 |
| 相机估计 | 从选帧估计焦距、镜头畸变、相机位姿和三维点。在多个重建分量中优先选择注册视角最多者，使用其校正图像与点初始化训练。 |
| 展示训练 | Brush 0.3.0，Metal，图像长边至多 768 像素，2,400 步，SH 1 阶，每 60 步细化、至第 1,900 步停止增长，上限 80,000 个高斯。记录训练器报告的步数和点数。 |
| 查看 | 从中段画面结合中央区域清晰度、可跟踪特征选取默认机位。相机姿态及主点来自 COLMAP，按相机画幅显示；旋转中心取画面中心附近的可见点深度。 |

适合从不同位置拍摄同一静止物体，并让相邻帧保留足够重叠。工作台重建的是拍到的整个场景，桌面也会进入模型。每次重建会重新估计相机和训练，结果点数、耗时随视频及运行而变化。

每个网页任务存到 `outputs/scenes/<任务ID>/`。其中 `source.mov` 或 `source.mp4` 是上传原件，`job.json` 保存导入记录，`progress.json` 保存阶段进度，`dataset/` 保存校正图像与稀疏模型，`camera.json` 和 `reference.jpg` 对应该次默认机位，`model.ply` 是可导出的高斯模型。实际计数与分段用时见 `metrics.json`，完整运行信息见 `worker.log`、`train.log`。

命令行复现须为本次运行提供新的输出目录。下面的独立离线渲染直接读取同一 PLY 与相机，可与浏览器复位后的画面对照。

```sh
run_dir="outputs/manual/$(date +%Y%m%d-%H%M%S)"
.venv/bin/python -u scripts/reconstruct_video.py --video "/path/to/capture.MOV" --scene "$run_dir"
.venv/bin/python scripts/render_reference.py "$run_dir/model.ply" "$run_dir/camera.json" "$run_dir/offline.png" --degree 1
```

## 初始化对比实验

「初始化对比」读取 Banana 固定实验的 CSV 和冻结配置，展示相同留出机位的真实照片、A 均匀采样、B 置信度加权采样。页面可切换第 08、15 帧，或打开相应的 A/B 模型。每组 598 个初始点、200 步；三组配对种子 42、43、44 在两个留出视角上的 B−A 平均值为 **+0.1605 dB PSNR**。该数值属于 VGGT + OpenSplat 协议。种子 42、第 15 帧的 PSNR 分别为 A **20.8323 dB**、B **21.0116 dB**。新视频的详情只列本次实测结果。[配对实验与复现步骤](experiments/banana/initialization.md) · [OpenSplat/MPS 基线](experiments/banana/README.md) · [逐图分数](experiments/banana/results/vggt-init-scores.csv)

加载已有实验需要本地的 `data/derived/banana-opensplat/` 与 `outputs/banana-init-ab/`。仓库保留了数据清单、训练与评估脚本、MPS 补丁、分数和哈希。重新准备 Banana 时用 `experiments/banana/split.json` 中的公开样例来源，对照清单运行 `scripts/prepare_baseline.py` 和 `scripts/export_opensplat.py`，再按实验说明推理和训练。工作台在缺少实验资产时显示具体错误。

## 参考与第三方组件

- 工作流程参考 OOOSplat 公开 README 中的视频导入、选帧、相机估计、训练与预览。OrbitSplat 自行实现网页布局和交互、任务与模型存储、进度采集、真实相机机位转换、离线渲染核验，以及基于冻结结果的初始化实验台。应用代码、文案与视觉素材均由本项目独立组织。[OOOSplat](https://github.com/ooolabdev/ooosplat)
- FFmpeg/ffprobe 解码视频并读取元数据，COLMAP 的官方 PyCOLMAP 绑定估计相机，Brush 在 M1 Pro 上以 Metal 训练并导出 Gaussian PLY。[FFmpeg](https://ffmpeg.org/) · [COLMAP](https://github.com/colmap/colmap) · [Brush](https://github.com/ArthurBrussee/brush)
- 浏览器本地加载 Three.js r170、OrbitControls 和 GaussianSplats3D 0.4.7。渲染器和控制器按 MIT 许可证随库保存在 `static/vendor/`。[Three.js](https://github.com/mrdoob/three.js) · [GaussianSplats3D](https://github.com/mkkellogg/GaussianSplats3D)
- 既有研究工作使用 VGGT 估计几何和置信度，使用 OpenSplat 训练与验证。固定版本、MPS 修复和数据来源见各实验说明。[VGGT](https://github.com/facebookresearch/vggt) · [OpenSplat](https://github.com/pierotofy/OpenSplat)

## 浏览器验收复现

安装桌面 Chrome 与 Node.js 后，在运行中的服务上执行以下命令。脚本经文件选择器导入真实视频并点击开始，检查旋转、缩放、复位、刷新、历史重开、对比切换与两组模型加载。会实际创建新的本地训练任务。截图和浏览器记录位于 `outputs/acceptance/<任务ID>/`。

```sh
npm install --no-save --package-lock=false playwright-core@1.65.2
node scripts/verify_workbench.cjs "/path/to/capture.MOV"
```

### M1 Pro 实测记录 · 2026-12-03

测试机为 16 GB MacBook Pro M1 Pro，使用项目已有的 `IMG_1446.MOV`（4.02 秒，1920 × 1080，HEVC，iPhone 实拍桌上的笔）。两次运行各自从源视频重新选帧、估计位姿并训练。下表的总耗时为首次分段操作的墙钟时间及网页连续重建的内部计时。

| 实际运行 | 原始帧 → 选帧 → 注册视角 | 稀疏点 → 最终高斯 | 训练步数 | 训练 / 总耗时 |
| --- | --- | --- | ---: | ---: |
| 首次本机验证 | 241 → 40 → 40 | 4,608 → 69,827 | 2,400 | 113 s / 134.84 s |
| 8766 网页重新上传 | 241 → 40 → 40 | 4,611 → 70,291 | 2,400 | 106.29 s / 120.06 s |

网页任务 `c347c08d061f41fdadde50251026fbf9` 的产物位于 `outputs/scenes/c347c08d061f41fdadde50251026fbf9/model.ply`。上传原件与项目中源 MOV 的 SHA-256 相同。浏览器自动打开了这个任务的模型 URL，拖动、缩放后画面有变化，复位、刷新及从最近场景重开均成功。选中的实拍机位是 `frame_00018.jpg`。同一模型与机位的独立离线图和网页图中，笔尖均向左，笔身的位置、大小及轮廓一致。拍摄覆盖的是桌面上方一段弧线，转到素材范围以外可看到桌面边缘的浮点，笔的底面缺少实拍约束。

本机同名验收目录 `outputs/acceptance/c347c08d061f41fdadde50251026fbf9/` 内有 `scene.png`、`frame-15.png`、`same-camera.png`、`rotated.png`、`reset.png` 及 `browser.json`。另外验证了页面拖放导入，实际得到 600 × 338 的预览图和 4.02 秒时长。浏览器还按 08 → 15 → 08 逐次核对了标题、三张图片以及两臂分数，并成功打开两组实验模型。

接手时，8766 由 PID 74440 从 Claude 工作树 `.claude/worktrees/festive-bose-81ba15` 提供。该进程早于磁盘上的服务端改动启动；其页面已向 `POST /api/jobs?name=IMG_1446.MOV` 发请求，旧进程实际返回 HTTP 404 和 `text/html`。客户端直接解析 JSON，因而出现 `Unexpected token '<'`。本轮在主工作区整合任务和实验资源，旧工作树及其中的改动保留。8766 现从主工作区提供页面和 API；本次日志记录上传返回 201 JSON、开始返回 202 JSON、该任务模型返回 200。客户端会检查响应类型，未识别的 API 路径返回包含错误信息的 JSON。
