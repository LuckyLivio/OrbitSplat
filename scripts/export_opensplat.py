"""Export audited prepared splits to native OpenSplat nerfstudio inputs."""
import argparse
import json
import shutil
from pathlib import Path
import numpy as np


def export(source, destination):
    cameras = json.loads((source / 'cameras.json').read_text())
    audit = json.loads((source / 'preparation.json').read_text())
    assert audit['public_point_cloud_read'] is False
    observations = json.loads((source / 'initial_observations.json').read_text())['pairs']
    train_names = {c['name'] for c in cameras['train']}
    assert all(a in train_names and b in train_names for a, b in observations)
    with np.load(source / 'initial_points.npz') as points:
        xyz, rgb = points['xyz'], points['rgb']
    assert len(xyz) == len(observations) == audit['initial_points']
    assert np.isfinite(xyz).all() and np.isfinite(rgb).all()
    for split, records in cameras.items():
        out = destination / split
        (out / 'images').mkdir(parents=True, exist_ok=True)
        frames = []
        for camera in records:
            image = source / camera['image']
            shutil.copy2(image, out / 'images' / camera['name'])
            k = np.array(camera['K'])
            # Prepared c2w uses OpenCV axes; OpenSplat's nerfstudio loader expects OpenGL.
            pose = np.array(camera['c2w']) @ np.diag([1, -1, -1, 1])
            frames.append({'file_path': 'images/' + camera['name'],
                           'w': camera['width'], 'h': camera['height'],
                           'fl_x': float(k[0, 0]), 'fl_y': float(k[1, 1]),
                           'cx': float(k[0, 2]), 'cy': float(k[1, 2]),
                           'k1': 0, 'k2': 0, 'k3': 0, 'p1': 0, 'p2': 0,
                           'transform_matrix': pose.tolist()})
        (out / 'transforms.json').write_text(json.dumps({'camera_model': 'OPENCV', 'ply_file_path': 'reconstruction.ply', 'frames': frames}, indent=2))
        # Every split receives exactly the same TRAIN-ONLY initialization, never public points.
        with (out / 'reconstruction.ply').open('w') as f:
            f.write('ply\nformat ascii 1.0\nelement vertex %d\n' % len(xyz))
            f.write('property float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n')
            for point, color in zip(xyz, np.clip(np.rint(rgb * 255), 0, 255).astype(int)):
                f.write(' '.join(map(str, [*point, *color])) + '\n')
        assert len(list((out / 'images').glob('*.png'))) == len(records), 'Unexpected stale images in export'
    print(json.dumps({'splits': {k: len(v) for k, v in cameras.items()}, 'training_initial_points': len(xyz), 'output': str(destination)}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, default=Path('data/derived/banana-baseline'))
    parser.add_argument('--output', type=Path, default=Path('data/derived/banana-opensplat'))
    args = parser.parse_args()
    export(args.source, args.output)
