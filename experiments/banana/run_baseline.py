"""Run the fixed banana experiment on the prepared Mac inputs."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sysconfig
import time

import cv2
import numpy as np

from check_opensplat_update import compare, read_checkpoint


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = ROOT / 'data/derived/banana-opensplat'
BINARY = ROOT / '.upstream/opensplat/build/opensplat'
TORCH_LIB = Path(sysconfig.get_path('purelib')) / 'torch/lib'
STEPS = 200


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def verify_inputs(splits=('train', 'val', 'test')):
    for line in (HERE / 'prepared.sha256').read_text().splitlines():
        digest, name = line.split('  ', 1)
        if Path(name).parts[0] not in splits:
            continue
        if hashlib.sha256((DATA / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f'Prepared input differs from the fixed experiment: {name}')


def run(split, steps, options, log, cpu, *, scene=None):
    command = [
        str(BINARY), str(scene if scene is not None else DATA / split), '--num-iters', str(steps), '--num-downscales', '0',
        '--sh-degree', '1', '--densify-from', '201', '--densify-until', '201',
        '--no-edge-guidance', '--no-masks',
    ]
    if cpu:
        command.append('--cpu')
    command.extend(map(str, options))
    env = {'DYLD_LIBRARY_PATH': str(TORCH_LIB)}
    save_json(log.with_suffix('.command.json'), {'argv': command, 'cwd': str(ROOT), 'env_overrides': env})
    started = time.perf_counter()
    with log.open('w') as stream:
        result = subprocess.run(command, cwd=ROOT, env=os.environ | env,
                                stdout=stream, stderr=subprocess.STDOUT)
    elapsed = time.perf_counter() - started
    if result.returncode:
        raise RuntimeError(f'OpenSplat exited with {result.returncode}. See {log}')
    device = 'CPU' if cpu else 'MPS'
    if f'Using {device}' not in log.read_text().splitlines():
        raise RuntimeError(f'Expected OpenSplat to use {device}. See {log}')
    return elapsed


def train(steps, weight, directory, cpu, *, scene=None):
    model = directory / 'model.ply'
    log = directory / 'train.log'
    elapsed = run('train', steps, ['--ssim-weight', weight, '-o', model], log, cpu, scene=scene)
    rows = re.findall(r'^Step (\d+): (\S+)', log.read_text(), re.MULTILINE)
    if [int(step) for step, _ in rows] != list(range(1, steps + 1)):
        raise RuntimeError(f'Missing training steps in {log}')
    if not all(math.isfinite(float(loss)) for _, loss in rows):
        raise RuntimeError(f'Nonfinite training loss in {log}')
    read_checkpoint(model, steps)
    with (directory / 'loss.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['step', 'loss'])
        writer.writerows(rows)
    return model, elapsed


def metrics(gt, render):
    x, y = gt.astype(np.float64) / 255, render.astype(np.float64) / 255
    mse = np.mean((x - y) ** 2)
    psnr = -10 * math.log10(max(mse, 1e-15))

    def blur(a):
        return cv2.GaussianBlur(a, (11, 11), 1.5)

    mx, my = blur(x), blur(y)
    vx, vy = blur(x * x) - mx * mx, blur(y * y) - my * my
    cov = blur(x * y) - mx * my
    ssim_map = ((2 * mx * my + .01**2) * (2 * cov + .03**2)
                / ((mx * mx + my * my + .01**2) * (vx + vy + .03**2)))
    return psnr, float(ssim_map[5:-5, 5:-5].mean())


def evaluate(split, model, directory, cpu):
    directory.mkdir()
    elapsed = run(split, STEPS, ['--resume', model, '--eval-only', directory],
                  directory / 'eval.log', cpu)
    rows = []
    frames = json.loads((DATA / split / 'transforms.json').read_text())['frames']
    for frame in frames:
        name = Path(frame['file_path'])
        gt = cv2.imread(str(directory / f'{name.stem}_gt.png'))
        render = cv2.imread(str(directory / f'{name.stem}_render.png'))
        source = cv2.imread(str(DATA / split / name))
        if gt is None or render is None or render.shape != gt.shape or not np.array_equal(gt, source):
            raise ValueError(f'Evaluation pair does not match prepared input {name}')
        psnr, ssim = metrics(gt, render)
        if not cv2.imwrite(str(directory / f'{name.stem}_comparison.png'), np.hstack((gt, render))):
            raise OSError(f'Could not save comparison for {name}')
        rows.append({'view': name.name, 'psnr': psnr, 'ssim': ssim})
    result = {'views': rows, 'mean_psnr': float(np.mean([r['psnr'] for r in rows])),
              'mean_ssim': float(np.mean([r['ssim'] for r in rows])), 'render_seconds': elapsed}
    save_json(directory / 'metrics.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True, help='New directory for this run')
    parser.add_argument('--cpu', action='store_true', help='Use the native Mac CPU backend')
    parser.add_argument('--smoke', action='store_true', help='Save and compare step 0 and 1, training views only')
    args = parser.parse_args()
    verify_inputs()
    if not (TORCH_LIB / 'libomp.dylib').is_file():
        parser.error('Use the project .venv interpreter with the existing torch/lib runtime')
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    save_json(output / 'config.json', {
        'backend': 'CPU' if args.cpu else 'MPS', 'steps': [0, 1] if args.smoke else STEPS,
        'ssim_weights': [0.0] if args.smoke else [0.0, 0.2],
        'counts': {'train': 10, 'val': 2, 'test': 2}, 'training_seed': 42,
        'binary_sha256': hashlib.sha256(BINARY.read_bytes()).hexdigest(),
        'prepared_manifest_sha256': hashlib.sha256((HERE / 'prepared.sha256').read_bytes()).hexdigest(),
    })
    if args.smoke:
        models = []
        for step in (0, 1):
            dest = output / f'step-{step}'
            dest.mkdir()
            model, _ = train(step, 0.0, dest, args.cpu)
            models.append(model)
        update = compare(*models)
        save_json(output / 'update.json', update)
        print(json.dumps(update, indent=2))
        return

    candidates = []
    for weight in (0.0, 0.2):
        dest = output / f'ssim-{weight:g}'
        dest.mkdir()
        model, elapsed = train(STEPS, weight, dest, args.cpu)
        validation = evaluate('val', model, dest / 'val', args.cpu)
        candidates.append({'ssim_weight': weight, 'model': str(model), 'train_seconds': elapsed,
                           'val_mean_psnr': validation['mean_psnr'], 'val_mean_ssim': validation['mean_ssim']})
    best = max(candidates, key=lambda c: c['val_mean_psnr'])
    save_json(output / 'selection.json', {'candidates': candidates, 'selected': best})
    result = evaluate('test', best['model'], output / 'test', args.cpu)
    save_json(output / 'test_summary.json', result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
