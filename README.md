# OrbitSplat

Mac 本地视频到三维重建与新视角渲染实验工作台。

> 当前状态：项目基础环境已创建，MPS 检测可用。**尚未验证 VGGT 推理、点云/相机导出或 Gaussian 训练。**官方 VGGT 权重约 4.8 GiB；本机到 Hugging Face 下载速度约 5 MiB/s，首轮下载超时，未伪称推理成功。

## 当前环境

- MacBook Pro 18,3，Apple M1 Pro，16 GB 统一内存；磁盘可用约 76 GiB（2026-12-03 检查）。
- Python 3.11.9，arm64。系统 PyTorch 2.11.0 支持 MPS；项目 `.venv` 中已安装 PyTorch 2.15.0 / torchvision 0.29.2，MPS built/available。以实际推理成功为准。
- 上游版本：VGGT `a288dd0f14786c93483e45524328726ab7b1b4ce`；OpenSplat `2b90bb46088b9a7e3ca298e5ea64193f9b48c1a4`；gsplat `512d366b67073d77ca099ede742683c165dfc23b`。

## 公开样例

样例取自 VGGT 官方仓库 `examples/kitchen/images/`，源代码/图片随上游仓库提供；地址：`https://github.com/facebookresearch/vggt/tree/main/examples/kitchen/images`。当前目录中仅保留少量下载帧供后续本地验证，完整样例未必已成功下载。

VGGT 仓库在 2025-07-29 更新代码许可，当前代码可商业使用（排除军事用途）；原始 `facebook/VGGT-1B` 检查点的许可与新发布的商业检查点不同。商业使用应使用需申请的 `VGGT-1B-Commercial` 并自行核对许可。本项目不得将权重提交到 Git。

## 高斯训练现状

OpenSplat 官方 README 声明 macOS 默认采用 Metal/MPS，可 CPU 运行但慢；输入需含相机位姿和稀疏点，并明确不支持随机初始化。因此能否直接满足本项目指定的 A/B 初始点对照实验尚未验证。OpenSplat 仓库代码为 AGPLv3。gsplat 官方实现以 CUDA 加速为目标，Windows RTX 入口尚未在该硬件验证。

## 当前阻塞

真实 VGGT 推理暂未开始：官方权重下载约 4.8 GiB，当前网络吞吐约 5 MiB/s，首轮 180 秒下载任务未能完成；尚未确认可恢复下载能否成功。VGGT 官方 quick start 与模型实现中有 CUDA 专用自动混合精度写法，示例也会查询 CUDA capability；MPS 推理需进行最小适配并经真实模型运行验证，不能仅靠 MPS 探测通过。

## 安全与本地文件

`.gitignore` 排除本地虚拟环境、上游源码副本、检查点、视频、缓存、PLY/训练产物和输出。自采 MOV 建议放到 `data/videos/`，此目录不会提交到 Git。项目的 GitHub 认证已可用，但远端查询当前显示 `LuckyLivio/OrbitSplat` 为 **Public**，而非用户说明的私有空仓库；未推送任何内容。

## 尚未实现

中文网页工作台、视频上传/竖拍方向处理、真实重建任务、点云和轨迹查看、高斯场景展示、A/B 评测、Windows gsplat 入口，以及端到端浏览器验收均尚未实现。此 README 只记录当前已观察到的事实；后续达到真实可运行里程碑后再扩充启动和演示步骤。
