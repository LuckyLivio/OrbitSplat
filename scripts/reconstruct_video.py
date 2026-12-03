"""Reconstruct one real MOV/MP4 in its own scene directory on Apple Silicon."""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time
import traceback

import numpy as np
import pycolmap

from scene_geometry import choose_camera, estimate, extract


ROOT = Path(__file__).resolve().parents[1]
LOCAL_BRUSH = ROOT / ".upstream/brush/brush-app-aarch64-apple-darwin/brush_app"
STEPS = 2400
TRAIN_RESOLUTION = 768
MAX_GAUSSIANS = 80000


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
    temporary.replace(path)


class Progress:
    def __init__(self, scene):
        self.path = scene / "progress.json"
        self.start = self.stage_start = time.monotonic()
        self.stage = None
        self.stage_seconds = {}

    def elapsed(self):
        return round(time.monotonic() - self.start, 3)

    def __call__(self, stage, message, current=None, total=None, unit=None):
        now = time.monotonic()
        if self.stage != stage:
            if self.stage:
                self.stage_seconds[self.stage] = round(now - self.stage_start, 3)
            self.stage_start = now
            self.stage = stage
        write_json(self.path, {"stage": stage, "message": message, "current": current, "total": total,
                               "unit": unit, "elapsed_seconds": self.elapsed()})


def brush_path():
    binary = os.environ.get("ORBITSPLAT_BRUSH") or (LOCAL_BRUSH if LOCAL_BRUSH.is_file() else shutil.which("brush_app"))
    if not binary:
        raise FileNotFoundError("找不到 Brush。请按照 README 安装 Apple Silicon 版，或设置 ORBITSPLAT_BRUSH")
    return str(Path(binary).resolve())


def train(scene, progress):
    binary = brush_path()
    version = subprocess.check_output([binary, "--version"], text=True).strip()
    command = [binary, str(scene / "dataset"), "--total-steps", str(STEPS),
               "--sh-degree", "1", "--max-resolution", str(TRAIN_RESOLUTION),
               "--refine-every", "60", "--growth-select-fraction", "0.16", "--growth-stop-iter", "1900",
               "--max-splats", str(MAX_GAUSSIANS), "--export-every", str(STEPS),
               "--export-path", str(scene), "--export-name", "trained_{iter}.ply"]
    print(command, flush=True)
    env = os.environ | {"RUST_LOG": "warn,brush_cli=info,cubecl_wgpu::runtime=info,brush_dataset::formats::colmap=info"}
    progress("training", "Brush 正在初始化 GPU", 0, STEPS, "步")
    adapter = backend = None
    finished = False
    with (scene / "train.log").open("w") as log:
        log.write(json.dumps(command) + "\n")
        with subprocess.Popen(command, cwd=scene, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              env=env, text=True, errors="replace") as proc:
            for line in proc.stdout:
                log.write(line)
                log.flush()
                device = re.search(r'Using adapter AdapterInfo .*?name: "([^"]+)".*?backend: (\w+)', line)
                if device:
                    adapter, backend = device.groups()
                tick = re.search(r"Refine iter (\d+), (\d+) splats", line)
                if tick:
                    step, count = map(int, tick.groups())
                    progress("training", f"Brush 优化中 · {count:,} 个高斯", step, STEPS, "步")
                finished |= "Done training! Took" in line
            if proc.wait():
                raise RuntimeError("Brush 运行失败，请查看场景的 train.log")
    artifact = scene / f"trained_{STEPS}.ply"
    if not finished or not artifact.is_file():
        raise RuntimeError("Brush 未输出最终步数的 Gaussian PLY，请查看 train.log")
    progress("training", "Brush 训练完成", STEPS, STEPS, "步")
    return artifact, {"trainer": "Brush", "trainer_version": version, "device": adapter,
                      "backend": backend, "training_steps": STEPS, "train_resolution_limit": TRAIN_RESOLUTION,
                      "sh_degree": 1, "max_gaussians": MAX_GAUSSIANS}


def verify_ply(path):
    """Both the count and the finite vertex records must match Brush's binary float export."""
    with path.open("rb") as stream:
        lines = []
        while stream.tell() < 16384:
            line = stream.readline(1024)
            if not line:
                raise ValueError("Gaussian PLY 文件不完整")
            if line.strip() == b"end_header":
                break
            lines.append(line.decode("ascii").strip())
        else:
            raise ValueError("Gaussian PLY 头部无效")
        if lines[:2] != ["ply", "format binary_little_endian 1.0"]:
            raise ValueError("需要二进制小端 Gaussian PLY")
        count = int(next(line.split()[2] for line in lines if line.startswith("element vertex ")))
        names = [line.split()[2] for line in lines if line.startswith("property float ")]
        required = {"x", "y", "z", "opacity", "rot_0", "rot_1", "rot_2", "rot_3",
                    "scale_0", "scale_1", "scale_2", "f_dc_0", "f_dc_1", "f_dc_2"}
        if count <= 0 or not required.issubset(names):
            raise ValueError("Gaussian PLY 缺少必要属性")
        records = np.fromfile(stream, dtype="<f4")
        if records.size != count * len(names) or not np.isfinite(records).all():
            raise ValueError("Gaussian PLY 的数据大小或数值无效")
    return count


def reconstruct(video, scene):
    scene.mkdir(parents=True, exist_ok=True)
    # The caller owns source.mov/source.mp4 and job.json. Never overwrite an existing run.
    if any((scene / name).exists() for name in ("progress.json", "frames", "model.ply")):
        raise FileExistsError("场景已有重建记录，请为本次任务新建独立目录")
    progress = Progress(scene)
    try:
        source = extract(video, scene, progress)
        model = estimate(scene, source["selected_frames"], progress)
        camera = choose_camera(model, scene)
        write_json(scene / "camera.json", camera)
        artifact, training = train(scene, progress)
        progress("export", "核验高斯属性和训练产物")
        count = verify_ply(artifact)
        artifact.replace(scene / "model.ply")
        stage_seconds = dict(progress.stage_seconds)
        stage_seconds["export"] = round(time.monotonic() - progress.stage_start, 3)
        metrics = source | training | {
            "gaussians": count, "registered_cameras": model.num_reg_images(), "seed_points": model.num_points3D(),
            "camera_frame": camera["frame"], "sfm_backend": f"COLMAP (PyCOLMAP {pycolmap.__version__})",
            "stage_seconds": stage_seconds, "elapsed_seconds": progress.elapsed(),
        }
        write_json(scene / "metrics.json", metrics)
        progress("completed", "重建完成", STEPS, STEPS, "步")
        print(json.dumps(metrics, ensure_ascii=False), flush=True)
    except Exception as error:
        progress("failed", str(error))
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--scene", required=True, type=Path)
    args = parser.parse_args()
    try:
        reconstruct(args.video.resolve(), args.scene.resolve())
    except Exception:
        traceback.print_exc()
        raise SystemExit(1)
