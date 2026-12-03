"""Read frozen paired comparisons and publish only the assets used in the study."""
import csv
import json
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / 'experiments/banana/results'
RUN = ROOT / 'outputs/banana-init-ab/runs/seed-42'
TEST = ROOT / 'data/derived/banana-opensplat/test'
FRAMES = ('frame_00008', 'frame_00015')
ARMS = ('A', 'B')


def assets():
    files = {f'{arm}/model.ply': RUN / arm / 'model.ply' for arm in ARMS}
    for frame in FRAMES:
        files[f'{frame}/truth.png'] = TEST / 'images' / (frame + '.png')
        for arm in ARMS:
            files[f'{frame}/{arm}.png'] = RUN / arm / 'test' / (frame + '_render.png')
    return files


def camera(record, points):
    pose = record['transform_matrix']
    origin = [row[3] for row in pose[:3]]
    forward = [-row[2] for row in pose[:3]]
    depths = [sum((v - o) * f for v, o, f in zip(point, origin, forward)) for point in points]
    return dict(width=record['w'], height=record['h'], fx=record['fl_x'], fy=record['fl_y'],
                cx=record['cx'], cy=record['cy'], c2w=pose, frame=Path(record['file_path']).stem,
                distance=median(z for z in depths if z > 0))


def comparison():
    if not all(p.is_file() for p in assets().values()):
        raise FileNotFoundError('请先按 experiments/banana/initialization.md 复现本机实验资产')
    config = json.loads((RESULTS / 'vggt-init-frozen.json').read_text())
    seed = config['representative_figure_seed']
    with (RESULTS / 'vggt-init-scores.csv').open() as f:
        metrics = {k: {} for k in FRAMES}
        for row in csv.DictReader(f):
            if int(row['seed']) == seed and row['split'] == 'test':
                metrics[Path(row['view']).stem][row['arm']] = {k: float(row[k]) for k in ('psnr', 'ssim')}
    with (RESULTS / 'vggt-init-paired-differences.csv').open() as f:
        paired = [r for r in csv.DictReader(f) if r['split'] == 'test']
    points_text = (RUN / 'A/input/reconstruction.ply').read_text().split('end_header\n', 1)[1]
    points = [list(map(float, line.split()[:3])) for line in points_text.splitlines() if line.strip()]
    cameras = {Path(r['file_path']).stem: camera(r, points) for r in
               json.loads((TEST / 'transforms.json').read_text())['frames']}
    base = '/api/banana/assets/'
    summary = dict(psnr_delta=mean(float(r['delta_psnr_B_minus_A']) for r in paired),
                   ssim_delta=mean(float(r['delta_ssim_B_minus_A']) for r in paired),
                   seeds=config['seeds'], points=config['draws_per_arm'], steps=config['steps'])
    return dict(available=True, seed=seed, summary=summary, metrics=metrics, cameras=cameras,
                frames={f: {k: f'{base}{f}/{k}.png' for k in ('truth', *ARMS)} for f in FRAMES},
                models={arm: f'{base}{arm}/model.ply' for arm in ARMS})
