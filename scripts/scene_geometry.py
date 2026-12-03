"""Frame selection and CPU structure-from-motion for the local Mac workbench."""
import filecmp
import json
import math
import shutil
import subprocess

import cv2
import numpy as np
import pycolmap as colmap

from video_media import frame_filter, sample_rate, video_duration


def probe_video(path):
    result = subprocess.run([
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height,nb_frames,duration,avg_frame_rate,r_frame_rate,color_transfer:format=duration",
        "-of", "json", str(path)
    ], capture_output=True, text=True, check=True)
    data = json.loads(result.stdout)
    if not data.get("streams"):
        raise ValueError("文件中没有视频轨道")
    stream = data["streams"][0]
    return stream, video_duration(data, stream)


def count_source_frames(video, stream):
    count = stream.get("nb_frames")
    if not str(count).isdigit() or int(count) <= 0:
        # Some containers omit nb_frames. Decode and count only when necessary.
        result = subprocess.check_output(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
                                          "-show_entries", "stream=nb_read_frames", "-of", "json", str(video)],
                                         text=True)
        count = json.loads(result)["streams"][0].get("nb_read_frames")
    if not str(count).isdigit() or int(count) <= 0:
        raise ValueError("FFprobe 未能读出源视频帧数，请检查文件是否完整")
    return int(count)


def sample_frames(video, image_dir, filters, target_count, progress, message):
    command = ["ffmpeg", "-nostdin", "-v", "error", "-progress", "pipe:1",
               "-i", str(video), "-map", "0:v:0", "-vf", filters, "-fps_mode", "passthrough",
               "-map_metadata", "-1", "-frames:v", "90", "-q:v", "2", str(image_dir / "frame_%05d.jpg")]
    print(command, flush=True)
    progress("frames", message, 0, target_count, "帧")
    with subprocess.Popen(command, stdout=subprocess.PIPE, text=True) as proc:
        for line in proc.stdout:
            if line.startswith("frame="):
                progress("frames", message, int(line.partition("=")[2]), target_count, "帧")
        if proc.wait():
            raise RuntimeError("FFmpeg 抽帧失败，请查看运行日志")
    frames = sorted(image_dir.glob("*.jpg"))
    unique = []
    for frame in frames:
        if not unique or not filecmp.cmp(frame, unique[-1], shallow=False):
            unique.append(frame)
    return frames, unique


def extract(video, scene, progress):
    stream, duration = probe_video(video)
    image_dir = scene / "frames"
    image_dir.mkdir()
    n_input = count_source_frames(video, stream)
    fps = sample_rate(stream, duration)
    target_count = max(1, min(n_input, 90, round(duration * fps)))
    scale = frame_filter(stream, 960)
    frames, unique = sample_frames(video, image_dir, f"fps={fps:.9f},{scale}", target_count, progress, "FFmpeg 抽帧")
    sampling = "timestamp"
    # fps can synthesize many copies of one frame across a VFR timestamp gap. In that case
    # sample uniformly over the original frame indices to retain the rest of the footage.
    if len(unique) != len(frames):
        for frame in frames:
            frame.unlink()
        select = f"select='gt(floor(n*{target_count}/{n_input}),floor((n-1)*{target_count}/{n_input}))'"
        frames, unique = sample_frames(video, image_dir, f"{select},{scale}", target_count, progress,
                                       "检测到重复画面，按原始帧序重新选帧")
        sampling = "frame_index"
    for duplicate in set(frames) - set(unique):
        duplicate.unlink()
    if len(unique) < 6:
        raise ValueError(f"仅选出 {len(unique)} 个不同画面。请移动相机沿主体拍摄更长的弧线")
    return {"input_frames": n_input, "selected_frames": len(unique), "video_seconds": duration,
            "sample_fps": fps, "sampling": sampling, "source_width": stream["width"], "source_height": stream["height"]}


def estimate(scene, count, progress):
    database = scene / "features.db"
    frames = scene / "frames"
    sparse = scene / "reconstructions"
    sparse.mkdir()
    threads = 6
    options = colmap.FeatureExtractionOptions()
    options.num_threads = threads
    options.sift.max_num_features = 5500
    reader = colmap.ImageReaderOptions()
    reader.camera_model = "SIMPLE_RADIAL"
    progress("features", "COLMAP 提取 SIFT 特征", 0, count, "帧")
    colmap.extract_features(database, frames, camera_mode=colmap.CameraMode.SINGLE, reader_options=reader,
                            extraction_options=options, device=colmap.Device.cpu)
    progress("features", "COLMAP 特征提取完成", count, count, "帧")
    progress("matching", "COLMAP 匹配相邻及跨帧特征")
    match = colmap.FeatureMatchingOptions()
    match.num_threads = threads
    pairing = colmap.SequentialPairingOptions()
    pairing.overlap = 8
    colmap.match_sequential(database, matching_options=match, pairing_options=pairing, device=colmap.Device.cpu)
    options = colmap.IncrementalPipelineOptions()
    options.num_threads = threads
    options.random_seed = 42
    options.min_model_size = min(10, count)
    progress("mapping", "COLMAP 估计相机与三维轨迹")
    result = colmap.incremental_mapping(database, frames, sparse, options)
    if not result:
        raise ValueError("COLMAP 无法注册相机。请保持主体静止，移动相机沿弧线拍摄，保留有纹理的背景")
    index, model = max(result.items(), key=lambda item: (item[1].num_reg_images(), item[1].num_points3D()))
    n_cameras = model.num_reg_images()
    if n_cameras < max(5, math.ceil(count / 4)) or model.num_points3D() < 60:
        raise ValueError(f"有效视角不足（{n_cameras}/{count} 帧，{model.num_points3D()} 个三维点）。请增加侧向移动与相邻画面重叠")
    progress("mapping", "COLMAP 校正畸变并导出已注册视图", n_cameras, count, "帧")
    dataset = scene / "dataset"
    colmap.undistort_images(dataset, sparse / str(index), frames, num_threads=threads)
    corrected = colmap.Reconstruction(dataset / "sparse")
    return corrected


def choose_camera(model, scene):
    """Prefer a sharp, centered, well-observed view near the middle of the trajectory."""
    images = sorted((model.image(i) for i in model.reg_image_ids()), key=lambda im: im.name)
    candidates = []
    for index, im in enumerate(images):
        cam = im.camera
        obs = [p for p in im.points2D if p.has_point3D()]
        if len(obs) < 8:
            continue
        coords = np.array([p.xy for p in obs]) / [cam.width, cam.height]
        central = (np.abs(coords - [.5, .5]) < [.30, .25]).all(axis=1)
        pixels = cv2.imread(str(scene / "dataset/images" / im.name), cv2.IMREAD_GRAYSCALE)
        h, w = pixels.shape
        crop = pixels[h // 4:3 * h // 4, w // 6:5 * w // 6]
        sharp = float(cv2.Laplacian(crop, cv2.CV_64F).var())
        centered = 1 - abs(index / max(1, len(images) - 1) - .45)
        score = math.log1p(sharp) * math.log1p(central.sum()) * centered
        candidates.append((score, im.name, im, obs, central))
    _, _, im, obs, central = max(candidates, key=lambda item: item[:2])
    cam = im.camera
    w2c = im.cam_from_world().matrix()
    pts = np.array([model.point3D(p.point3D_id).xyz for p in obs])
    depths = pts @ w2c[2, :3] + w2c[2, 3]
    valid = central & (depths > 0)
    distance = np.median(depths[valid] if valid.any() else depths[depths > 0])
    c2w = np.linalg.inv(np.vstack([w2c, [0, 0, 0, 1]])) @ np.diag([1, -1, -1, 1])
    shutil.copy2(scene / "dataset/images" / im.name, scene / "reference.jpg")
    return {"width": cam.width, "height": cam.height, "fx": cam.focal_length_x,
            "fy": cam.focal_length_y, "cx": cam.principal_point_x, "cy": cam.principal_point_y,
            "c2w": c2w.tolist(), "distance": float(distance), "frame": im.name}
