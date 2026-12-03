"""Predict geometry in one joint forward pass using the frozen banana training split."""
import argparse
import functools
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

SOURCE_REVISION = "a288dd0f14786c93483e45524328726ab7b1b4ce"
CHECKPOINT_SIZE = 5026874952
CHECKPOINT_SHA256 = "d15bf50a8615c8225ed48b51ea5cac673d82442ec0309036df555a053253afe0"
CHECKPOINT_POINTER = "https://huggingface.co/facebook/VGGT-1B/raw/860abec/model.pt"
ROOT = Path(__file__).resolve().parents[2]


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def training_inputs(train_dir):
    manifest = (ROOT / "experiments/banana/prepared.sha256").read_text()
    expected = {}
    for line in manifest.splitlines():
        digest, name = line.split(maxsplit=1)
        if name.startswith("train/"):
            expected[name.removeprefix("train/")] = digest
    transforms = train_dir / "transforms.json"
    if sha256(transforms) != expected["transforms.json"]:
        raise ValueError("Training camera manifest differs from the fixed split")
    paths = [train_dir / f["file_path"] for f in json.loads(transforms.read_text())["frames"]]
    if len(paths) != 10:
        raise ValueError("Expected ten training views")
    for path in paths:
        if sha256(path) != expected[path.relative_to(train_dir).as_posix()]:
            raise ValueError(f"Image differs from the prepared training split: {path}")
        with Image.open(path) as image:
            if image.size != (320, 213):
                raise ValueError(f"Unexpected exported training dimensions in {path}")
    return paths


def predict(images, checkpoint):
    from vggt.models import aggregator
    from vggt.models.vggt import VGGT
    from vggt.utils.geometry import unproject_depth_map_to_point_map
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    # Zero drop-path at every layer is the upstream default. Constructing its
    # uniform form avoids reading a meta-device scalar during weightless init.
    vit = functools.partial(aggregator.vit_large, drop_path_uniform=True)
    with torch.device("meta"), patch.object(aggregator, "vit_large", vit):
        model = VGGT(enable_point=False, enable_track=False).eval()
    state = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=True)
    active = {k: v for k, v in state.items() if not k.startswith(("track_head.", "point_head."))}
    model.load_state_dict(active, assign=True, strict=True)
    del state, active

    # Limit peak score storage by slicing only independent queries. Every
    # query retains all keys and values from all ten frames in global attention.
    sdpa = F.scaled_dot_product_attention

    def attention(q, k, v, dropout_p=0.0):
        if q.shape[-2] <= 1024:
            return sdpa(q, k, v, dropout_p=dropout_p)
        return torch.cat([sdpa(qi.contiguous(), k, v, dropout_p=dropout_p)
                          for qi in q.split(512, dim=-2)], dim=-2)

    rgb_input = images.unsqueeze(0).to("mps")
    model.aggregator.to(device="mps", dtype=torch.float16)
    print("Running joint MPS attention on ten training views", flush=True)
    with torch.inference_mode(), patch.object(F, "scaled_dot_product_attention", attention):
        tokens, start_index = model.aggregator(rgb_input.half())
        torch.mps.synchronize()
        del model.aggregator
        torch.mps.empty_cache()
        tokens = [t.float() if t is not None else None for t in tokens]
        print("Running trained camera and depth heads", flush=True)
        model.camera_head.to("mps")
        pose = model.camera_head(tokens)[-1].cpu()
        extrinsic, intrinsic = pose_encoding_to_extri_intri(pose, images.shape[-2:])
        del model.camera_head
        torch.mps.empty_cache()
        model.depth_head.to("mps")
        depth, confidence = model.depth_head(tokens, images=rgb_input, patch_start_idx=start_index, frames_chunk_size=1)
        depth = depth[0].cpu().numpy()
        confidence = confidence[0].cpu().numpy()
        extrinsic, intrinsic = extrinsic[0].numpy(), intrinsic[0].numpy()
        world = unproject_depth_map_to_point_map(depth, extrinsic, intrinsic)
    if not all(np.isfinite(a).all() for a in (extrinsic, intrinsic, world, depth, confidence)):
        raise ValueError("VGGT returned nonfinite camera or geometry outputs")
    if np.any(depth <= 0) or np.any(confidence <= 0):
        raise ValueError("VGGT returned nonpositive depth or confidence")
    return dict(extrinsic=extrinsic, intrinsic=intrinsic, depth=depth[..., 0],
                depth_conf=confidence, world_xyz=world)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", type=Path, default=ROOT / ".upstream/vggt")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "weights/vggt-1b-model.pt")
    parser.add_argument("--train", type=Path, default=ROOT / "data/derived/banana-opensplat/train")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/banana-init-ab/vggt")
    args = parser.parse_args()
    if (args.output / "predictions.npz").exists():
        raise FileExistsError("Use a fresh output directory")
    if args.checkpoint.stat().st_size != CHECKPOINT_SIZE or sha256(args.checkpoint) != CHECKPOINT_SHA256:
        raise ValueError("Checkpoint mismatches the official model.pt LFS pointer")
    revision = subprocess.check_output(["git", "-C", args.checkout, "rev-parse", "HEAD"], text=True).strip()
    if revision != SOURCE_REVISION or subprocess.run(["git", "-C", args.checkout, "diff", "--quiet", "HEAD", "--", "vggt"]).returncode:
        raise ValueError("Unexpected official VGGT source revision or local edits")
    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS unavailable")
    sys.path.insert(0, str(args.checkout.resolve()))
    from vggt.utils.load_fn import load_and_preprocess_images

    paths = training_inputs(args.train)
    images = load_and_preprocess_images([str(p) for p in paths], mode="crop")
    height, width = images.shape[-2:]
    # The fixed 320x213 export is landscape. In upstream crop mode it
    # undergoes only a PIL bicubic resize to width 518 and a 14-pixel height multiple.
    if (width, height) != (518, 350):
        raise ValueError(f"Unexpected model dimensions {width}x{height}")
    sx, sy = width / 320, height / 213
    affine = np.array([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1]])
    started = time.perf_counter()
    prediction = predict(images, args.checkpoint)
    pred_seconds = time.perf_counter() - started
    args.output.mkdir(parents=True, exist_ok=True)
    prediction.update(names=np.array([p.name for p in paths]), source_to_model=np.repeat(affine[None], len(paths), axis=0),
                      rgb=(images.permute(0, 2, 3, 1).numpy() * 255).round().astype(np.uint8))
    temporary = args.output / "predictions.partial.npz"
    np.savez(temporary, **prediction)
    metadata = dict(checkpoint_sha256=CHECKPOINT_SHA256, checkpoint_bytes=CHECKPOINT_SIZE, official_pointer=CHECKPOINT_POINTER,
                    source_url="https://github.com/facebookresearch/vggt", revision=revision, torch=torch.__version__, device="mps",
                    aggregator_dtype="float16", head_dtype="float32", joint_views=10, query_chunk=512, depth_head_frames_chunk_size=1,
                    world_coordinates="VGGT world; extrinsic is OpenCV camera-from-world; K in model pixel centers",
                    confidence="official depth_conf, paired with world_xyz unprojected from depth",
                    preprocessing=dict(function="load_and_preprocess_images(mode='crop')", input_wh=[320, 213], model_wh=[width, height],
                                       resampling="PIL bicubic", crop_ltrb=[0, 0, 0, 0], padding_ltrb=[0, 0, 0, 0],
                                       source_to_model_pixel_center=affine.tolist()),
                    frames=[dict(name=p.name, sha256=sha256(p)) for p in paths], inference_seconds=pred_seconds)
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    os.replace(temporary, args.output / "predictions.npz")
    print(f"Saved {width * height * len(paths):,} predictions in {pred_seconds:.1f}s", flush=True)


if __name__ == "__main__":
    main()
