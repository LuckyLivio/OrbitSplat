"""Align train-only VGGT predictions and sample paired banana initializations."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


SEEDS = (42, 43, 44)
N_POINTS = 598
DEPTH_TOLERANCE = 0.10
GL_TO_CV = np.diag([1., -1., -1., 1.])


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def quantiles(values):
    values = np.asarray(values)
    values = values[np.isfinite(values)]
    if not len(values):
        return {"count": 0}
    return dict(count=len(values), **dict(zip(("min", "p10", "median", "p90", "max"),
                                              np.percentile(values, [0, 10, 50, 90, 100]).tolist())))


def training_cameras(train, checksums):
    digest_by_file = {line.split(maxsplit=1)[1]: line.split(maxsplit=1)[0]
                      for line in checksums.read_text().splitlines()}
    transforms = train / "transforms.json"
    if sha256(transforms) != digest_by_file["train/transforms.json"]:
        raise ValueError("Reference transforms differ from the frozen training set")
    frames = json.loads(transforms.read_text())["frames"]
    names = [Path(frame["file_path"]).name for frame in frames]
    if len(names) != 10 or len(set(names)) != 10:
        raise ValueError("Expected ten distinct training views")
    poses = np.array([f["transform_matrix"] for f in frames]) @ GL_TO_CV
    ks = np.array([[[f["fl_x"], 0, f["cx"]], [0, f["fl_y"], f["cy"]], [0, 0, 1]]
                   for f in frames])
    sizes = [(f["w"], f["h"]) for f in frames]
    return names, poses, ks, sizes


def fit_similarity(centers, references):
    x = centers - centers.mean(0)
    y = references - references.mean(0)
    u, singular, vt = np.linalg.svd(y.T @ x)
    if singular[1] <= singular[0] * 1e-8:
        raise ValueError("Degenerate training-camera trajectory")
    signs = np.array([1., 1., np.linalg.det(u @ vt)])
    rotation = (u * signs) @ vt
    scale = np.dot(singular, signs) / np.sum(x * x)
    translation = references.mean(0) - scale * (rotation @ centers.mean(0))
    return scale, rotation, translation


def image_xy(points, pose, k):
    camera = (points - pose[:3, 3]) @ pose[:3, :3]
    pixels = camera @ k.T
    with np.errstate(divide="ignore", invalid="ignore"):
        return pixels[..., :2] / pixels[..., 2:], camera[..., 2]


def pixels_in_image(uv, width, height):
    return (np.isfinite(uv).all(axis=-1) & (uv[..., 0] >= -0.5) & (uv[..., 0] < width - 0.5)
            & (uv[..., 1] >= -0.5) & (uv[..., 1] < height - 0.5))


def nearest_pixels(uv, width, height):
    safe = np.where(np.isfinite(uv), uv, 0).clip([0, 0], [width - 1, height - 1])
    x, y = np.floor(safe + 0.5).astype(np.int32).T
    return y, x


def transfer_pixels(uv, affine):
    return uv @ affine[:2, :2].T + affine[:2, 2]


def track_errors(training_points, observations, names, poses, ks, affines, xyz, valid_depth):
    # Each reference point is the triangulation of a SIFT match between two training views.
    # Its projections approximate those two observed keypoints by the preparation residual.
    # Sample VGGT at one endpoint and project the prediction into the other camera in both directions.
    with np.load(training_points) as arrays:
        tracks = arrays["xyz"]
    metadata = json.loads(observations.read_text())
    pairs = np.array([[names.index(a), names.index(b)] for a, b in metadata["pairs"]])
    if len(tracks) != N_POINTS or pairs.shape != (N_POINTS, 2):
        raise ValueError("Unexpected training track count")
    per_source, errors, relative_depth = [], [], []
    for src in range(len(names)):
        track_ids, sides = np.where(pairs == src)
        dsts = pairs[track_ids, 1 - sides]
        uv, z = image_xy(tracks[track_ids], poses[src], ks[src])
        model_uv = transfer_pixels(uv, affines[src])
        h, w = xyz[src].shape[:2]
        y, x = nearest_pixels(model_uv, w, h)
        predicted = xyz[src, y, x]
        ok = pixels_in_image(model_uv, w, h) & (z > 0) & valid_depth[src, y, x]
        source_errors = []
        for dst in np.unique(dsts[ok]):
            idx = ok & (dsts == dst)
            reference_uv, reference_z = image_xy(tracks[track_ids[idx]], poses[dst], ks[dst])
            predicted_uv, predicted_z = image_xy(predicted[idx], poses[dst], ks[dst])
            front = (reference_z > 0) & (predicted_z > 0) & np.isfinite(predicted_uv).all(1)
            delta = np.linalg.norm(predicted_uv[front] - reference_uv[front], axis=1)
            source_errors.extend(delta.tolist())
            relative_depth.extend((np.abs(predicted_z[front] / reference_z[front] - 1)).tolist())
        per_source.append({"view": names[src], "attempted": len(track_ids),
                           "cross_view_error_px": quantiles(source_errors)})
        errors.extend(source_errors)
    return {
        "method": "For each train SIFT pair, sample aligned VGGT XYZ at the reference point's projection in one view and measure reprojection error in its matched other view, in original train PNG pixels. Both directions included. No tracks used to fit Sim(3).",
        "attempted": int(2 * len(tracks)), "cross_view_error_px": quantiles(errors),
        "fraction_within_10px_of_all_directions": np.count_nonzero(np.asarray(errors) <= 10) / (2 * len(tracks)),
        "relative_depth_error": quantiles(relative_depth), "per_source": per_source,
        "reference_sift_max_reprojection_px": float(np.max(metadata["reprojection_errors_pixels"])),
    }


def make_pool(xyz, rgb, confidence, valid, poses, ks, affines, sizes, names):
    n, h, w = confidence.shape
    yy, xx = np.indices((h, w))
    original_uv = np.column_stack((xx.ravel(), yy.ravel()))
    camera_ks = affines @ ks
    source_masks, ref_depths = [], []
    for i in range(n):
        photo_uv = transfer_pixels(original_uv, np.linalg.inv(affines[i]))
        from_photo = pixels_in_image(photo_uv, *sizes[i]).reshape(h, w)
        target_z = (xyz[i] - poses[i, :3, 3]) @ poses[i, :3, 2]
        mask = from_photo & valid[i] & (target_z > 0)
        source_masks.append(mask)
        ref_depths.append(np.where(mask, target_z, np.nan).astype(np.float32))

    ids, support_counts, checks = [], [], []
    for src in range(n):
        point_ids = np.flatnonzero(source_masks[src])
        points = xyz[src].reshape(-1, 3)[point_ids]
        support = np.zeros(len(points), dtype=np.uint8)
        for dst in range(n):
            if dst == src:
                continue
            uv, z = image_xy(points, poses[dst], camera_ks[dst])
            in_view = pixels_in_image(uv, w, h) & (z > 0)
            iy, ix = nearest_pixels(uv[in_view], w, h)
            observed_z = ref_depths[dst][iy, ix]
            support[in_view] += np.abs(z[in_view] - observed_z) <= DEPTH_TOLERANCE * observed_z
        keep = support >= 1
        ids.append(point_ids[keep] + src * h * w)
        support_counts.append(support[keep])
        own_uv, _ = image_xy(points, poses[src], ks[src])
        nominal_uv = transfer_pixels(original_uv[point_ids], np.linalg.inv(affines[src]))
        checks.append({"view": names[src], "valid_source": len(points), "kept": int(keep.sum()),
                       "own_reference_reprojection_px": quantiles(np.linalg.norm(own_uv - nominal_uv, axis=1)),
                       "other_views_supporting_kept": quantiles(support[keep])})
    ids = np.concatenate(ids)
    if len(ids) < N_POINTS or any(not view["kept"] for view in checks):
        raise ValueError(f"Too few supported points or a missing training view: {checks}")
    pool = {"xyz": xyz.reshape(-1, 3)[ids], "rgb": rgb.reshape(-1, 3)[ids],
            "confidence": confidence.ravel()[ids], "source_pixel_id": ids.astype(np.int32),
            "support_views": np.concatenate(support_counts)}
    return pool, checks


def save_samples(output, pool, pixels_per_view, names):
    count = len(pool["xyz"])
    p = pool["confidence"].astype(np.float64)
    rows = []
    for seed in SEEDS:
        folder = output / f"seed-{seed}"
        folder.mkdir()
        # Independent Exp(1) races give a uniform ordering. Scaling each
        # waiting time by 1/weight yields PPS sampling without replacement.
        clocks = np.random.default_rng(seed).exponential(size=count)
        indices = {}
        for arm, keys in [("A", clocks), ("B", clocks / p)]:
            selected = np.argpartition(keys, N_POINTS - 1)[:N_POINTS]
            ids = selected[np.argsort(keys[selected], kind="stable")]
            indices[arm] = ids
            np.save(folder / f"{arm}.npy", ids)
            ply = folder / f"{arm}.ply"
            with ply.open("w") as stream:
                stream.write(f"ply\nformat ascii 1.0\nelement vertex {len(ids)}\n")
                stream.write("property float x\nproperty float y\nproperty float z\n")
                stream.write("property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
                for pos, col in zip(pool["xyz"][ids], pool["rgb"][ids]):
                    stream.write(" ".join([*(format(v, ".9g") for v in pos), *map(str, col)]) + "\n")
            per_view = np.bincount(pool["source_pixel_id"][ids] // pixels_per_view, minlength=len(names))
            rows.append({"seed": seed, "arm": arm, "ply_sha256": sha256(ply),
                         "index_sha256": sha256(folder / f"{arm}.npy"), "unique_pool_indices": len(np.unique(ids)),
                         "source_counts": dict(zip(names, per_view.tolist())), "confidence": quantiles(pool["confidence"][ids])})
        overlap = len(np.intersect1d(indices["A"], indices["B"]))
        for row in rows[-2:]:
            row["paired_AB_overlap"] = overlap
    return rows


def main(args):
    names, poses, ks, sizes = training_cameras(args.train, args.checksums)
    with np.load(args.predictions, allow_pickle=False) as pred:
        if list(pred["names"]) != names:
            raise ValueError("VGGT prediction names differ from the fixed training views")
        extr, affines = pred["extrinsic"].astype(float), pred["source_to_model"].astype(float)
        raw_xyz, rgb, conf = pred["world_xyz"], pred["rgb"], pred["depth_conf"]
        depth = pred["depth"]
    n, h, w = depth.shape
    if (n != len(names) or conf.shape != depth.shape or raw_xyz.shape != (n, h, w, 3)
            or rgb.shape != raw_xyz.shape or rgb.dtype != np.uint8 or affines.shape != (n, 3, 3)
            or extr.shape != (n, 3, 4)):
        raise ValueError("Mismatched VGGT prediction fields")
    pred_rots = extr[:, :, :3].transpose(0, 2, 1)
    centers = -(pred_rots @ extr[:, :, 3:])[:, :, 0]
    ref_centers = poses[:, :3, 3]
    scale, rot, shift = fit_similarity(centers, ref_centers)
    aligned_centers = scale * (centers @ rot.T) + shift
    xyz = (scale * (raw_xyz @ rot.T) + shift).astype(np.float32)
    valid = np.isfinite(xyz).all(axis=-1) & np.isfinite(depth) & (depth > 0) & np.isfinite(conf) & (conf > 0)
    residual = np.linalg.norm(aligned_centers - ref_centers, axis=1)
    span = np.linalg.norm(ref_centers[:, None] - ref_centers, axis=2).max()
    rel_rotation = poses[:, :3, :3].transpose(0, 2, 1) @ (rot @ pred_rots)
    angles = np.rad2deg(np.arccos(np.clip((np.trace(rel_rotation, axis1=1, axis2=2) - 1) / 2, -1, 1)))
    tracks = track_errors(args.tracks / "initial_points.npz", args.tracks / "initial_observations.json",
                          names, poses, ks, affines, xyz, valid)
    pool, views = make_pool(xyz, rgb, conf, valid, poses, ks, affines, sizes, names)
    args.output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(args.output / "pool.npz", **pool)
    samples = save_samples(args.output, pool, w * h, names)
    report = {
        "predictions_sha256": sha256(args.predictions), "train_transforms_sha256": sha256(args.train / "transforms.json"),
        "scale": float(scale), "rotation": rot.tolist(), "translation": shift.tolist(),
        "fit": "Proper Sim(3), unweighted least squares on ten matched training camera centers. Reference OpenGL c2w converted to OpenCV by right-multiplying diag(1,-1,-1,1). VGGT extrinsics are OpenCV w2c.",
        "training_camera_span": float(span), "center_rmse_fraction_of_span": float(np.sqrt(np.mean(residual**2)) / span),
        "camera_center_error": dict(zip(names, residual.tolist())), "camera_attitude_error_deg": dict(zip(names, angles.tolist())),
        "checks": tracks, "per_view_pool": views, "raw_pixels": n * h * w, "pool_points": len(pool["xyz"]),
        "pool_sha256": sha256(args.output / "pool.npz"), "confidence": quantiles(pool["confidence"]),
        "pool_filter": "Finite aligned XYZ, finite positive depth/confidence, original image pixel, positive source-reference Z. Require at least one OTHER training view: project into its reference camera, sample nearest VGGT pixel, and require reference-camera Z agreement within 10% of the target map's Z. No confidence percentile filtering.",
        "pool_fields": "source_pixel_id = (train_index * model_height + y) * model_width + x, row-major. RGB is VGGT's input pixel. support_views excludes source. Sample NPY files index pool.npz rows.",
        "model_image_hw": [h, w], "names": names, "sampling": "One Exp(1) clock per pool point from NumPy default_rng(PCG64) per seed. A takes the smallest 598 clocks, B the smallest 598 clocks divided by raw positive depth_conf (probability proportional to weight without replacement). Both arms share all random clocks.",
        "numpy_version": np.__version__, "samples": samples,
    }
    (args.output / "alignment.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"{len(pool['xyz'])} common points; {len(samples)} samples; results in {args.output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, default=Path("outputs/banana-init-ab/vggt/predictions.npz"))
    parser.add_argument("--train", type=Path, default=Path("data/derived/banana-opensplat/train"))
    parser.add_argument("--tracks", type=Path, default=Path("data/derived/banana-baseline"))
    parser.add_argument("--checksums", type=Path, default=Path("experiments/banana/prepared.sha256"))
    parser.add_argument("--output", type=Path, default=Path("outputs/banana-init-ab/pool"))
    main(parser.parse_args())
