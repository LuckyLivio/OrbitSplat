"""Paired VGGT sampling experiment on the prepared banana scene and fixed MPS trainer."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from check_opensplat_update import COUNT, FIELDS, read_checkpoint
from run_baseline import BINARY, DATA, HERE, ROOT, STEPS, evaluate, save_json, train, verify_inputs


SEEDS = (42, 43, 44)
ARMS = ('A', 'B')
BINARY_HASH = 'b623bf6a06cb6c2267c74ef0100214ed5f92f61190b3bdf2059fe8a53cc9d84e'
DEFAULT_OUTPUT = ROOT / 'outputs/banana-init-ab'
WEIGHT = 0.2


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_text())


def inspect_input(sample, checkpoint):
    with sample.open('rb') as stream:
        for line in stream:
            if line.rstrip() == b'end_header':
                break
        points = np.loadtxt(stream)
    if points.shape != (COUNT, 6) or not np.isfinite(points).all():
        raise ValueError(f'Invalid initialization in {sample}')
    params = read_checkpoint(checkpoint, 0)
    xyz = params[:, [FIELDS.index(axis) for axis in ('x', 'y', 'z')]]
    dc = params[:, [FIELDS.index(f'f_dc_{i}') for i in range(3)]]
    rgb = np.rint((dc.astype(float) * 0.28209479177387814 + 0.5) * 255)
    if not np.allclose(points[:, :3], xyz, rtol=1e-6, atol=1e-6) or not np.array_equal(points[:, 3:], rgb):
        raise RuntimeError('Step-zero centers or colors disagree with the supplied PLY')
    return {'verified_rows': COUNT, 'max_xyz_abs_error': float(np.max(np.abs(points[:, :3] - xyz))),
            'color_bytes_equal': True}


def validate_arm(root, seed, arm):
    dest = root / 'runs' / f'seed-{seed}' / arm
    sample = root / 'pool' / f'seed-{seed}' / f'{arm}.ply'
    sample_hash = digest(sample)
    dest.mkdir(parents=True, exist_ok=False)
    scene = dest / 'input'
    scene.mkdir()
    for name in ('images', 'transforms.json'):
        (scene / name).symlink_to(DATA / 'train' / name)
    # A private copy keeps the audited native input with its corresponding model.
    (scene / 'reconstruction.ply').write_bytes(sample.read_bytes())

    init_dir = dest / 'step-0'
    init_dir.mkdir()
    zero_model, _ = train(0, WEIGHT, init_dir, False, scene=scene)
    proof = inspect_input(sample, zero_model)
    model, seconds = train(STEPS, WEIGHT, dest, False, scene=scene)
    for log in (init_dir / 'train.log', dest / 'train.log'):
        lines = log.read_text().splitlines()
        if 'Reading 598 points' not in lines or any(s.startswith('Discarding ') for s in lines):
            raise RuntimeError(f'Unexpected input size or discarded training camera in {log}')
    if digest(scene / 'reconstruction.ply') != sample_hash:
        raise RuntimeError('Training initialization changed during run')
    val = evaluate('val', model, dest / 'val', False)
    save_json(dest / 'validation.json', {
        'seed': seed, 'arm': arm, 'sample_sha256': sample_hash, 'step_zero': proof,
        'model_sha256': digest(model), 'train_seconds': seconds, 'val': val,
    })


def freeze(root):
    entries = []
    for seed in SEEDS:
        for arm in ARMS:
            dest = root / 'runs' / f'seed-{seed}' / arm
            result = load(dest / 'validation.json')
            model = dest / 'model.ply'
            sample = root / 'pool' / f'seed-{seed}' / f'{arm}.ply'
            if result['model_sha256'] != digest(model) or result['sample_sha256'] != digest(sample):
                raise RuntimeError(f'Artifacts changed after validation of {dest}')
            if result['seed'] != seed or result['arm'] != arm:
                raise RuntimeError(f'Mismatched seed or arm in {dest}')
            entries.append({'seed': seed, 'arm': arm, 'model_sha256': result['model_sha256'],
                            'sample_sha256': result['sample_sha256'], 'val_sha256': digest(dest / 'validation.json')})
    manifest = {'seeds': SEEDS, 'draws_per_arm': COUNT, 'training_seed': 42,
                'steps': STEPS, 'ssim_weight': WEIGHT, 'backend': 'MPS',
                'arms': {'A': 'uniform without replacement', 'B': 'confidence weighted without replacement'},
                'representative_figure_seed': SEEDS[0], 'heldout_models': entries,
                'pool_sha256': digest(root / 'pool/pool.npz'),
                'alignment_sha256': digest(root / 'pool/alignment.json'),
                'inference_metadata_sha256': digest(root / 'vggt/metadata.json'),
                'prepared_sha256': digest(HERE / 'prepared.sha256'), 'binary_sha256': digest(BINARY)}
    path = root / 'runs/frozen.json'
    if path.exists():
        if load(path) != json.loads(json.dumps(manifest)):
            raise RuntimeError('Experiment differs from the previously frozen configuration')
    else:
        save_json(path, manifest)
    return entries


def summarize(root):
    measurements, pairs = [], []
    for seed in SEEDS:
        data = {}
        for arm in ARMS:
            dest = root / 'runs' / f'seed-{seed}' / arm
            run = load(dest / 'validation.json')
            data[arm] = {'val': run['val'], 'test': load(dest / 'test/metrics.json')}
            for split, result in data[arm].items():
                for row in result['views']:
                    measurements.append({'seed': seed, 'arm': arm, 'split': split, **row,
                                         'train_seconds': run['train_seconds'], 'split_render_seconds': result['render_seconds']})
        for split in ('val', 'test'):
            a, b = data['A'][split], data['B'][split]
            if [r['view'] for r in a['views']] != [r['view'] for r in b['views']]:
                raise RuntimeError(f'Inconsistent view order for {split}')
            for ra, rb in zip(a['views'], b['views']):
                pairs.append({'seed': seed, 'split': split, 'view': ra['view'],
                              'delta_psnr_B_minus_A': rb['psnr'] - ra['psnr'],
                              'delta_ssim_B_minus_A': rb['ssim'] - ra['ssim']})
    for name, rows in [('scores', measurements), ('paired_differences', pairs)]:
        with (root / 'runs' / f'{name}.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
    summary = {}
    for split in ('val', 'test'):
        for arm in ARMS:
            rows = [r for r in measurements if (r['split'], r['arm']) == (split, arm)]
            summary[f'{split}_{arm}'] = {m: float(np.mean([r[m] for r in rows])) for m in ('psnr', 'ssim', 'train_seconds', 'split_render_seconds')}
        summary[f'{split}_B_minus_A'] = {m: summary[f'{split}_B'][m] - summary[f'{split}_A'][m] for m in ('psnr', 'ssim')}
    save_json(root / 'runs/summary.json', summary)
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['validate', 'test'])
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT, help='Experiment root containing the sampled pool')
    parser.add_argument('--seeds', type=int, nargs='+', choices=SEEDS, help='Sampling seeds to train in the validation phase')
    args = parser.parse_args()
    root = args.output.resolve()
    if digest(BINARY) != BINARY_HASH:
        parser.error('Expected the verified MPS binary from the 649d47e baseline')
    verify_inputs(('train', 'val'))
    if args.phase == 'validate':
        if (root / 'runs/frozen.json').exists():
            parser.error('This experiment has already been frozen for held-out evaluation')
        for seed in args.seeds or SEEDS:
            # Alternate execution order to balance warm-up in paired timings.
            for arm in ARMS if seed % 2 == 0 else reversed(ARMS):
                validate_arm(root, seed, arm)
        return
    if args.seeds:
        parser.error('Test evaluates all frozen models together')
    models = freeze(root)
    verify_inputs(('test',))
    for entry in models:
        dest = root / 'runs' / f"seed-{entry['seed']}" / entry['arm']
        if not (dest / 'test/metrics.json').exists():
            evaluate('test', dest / 'model.ply', dest / 'test', False)
    summarize(root)


if __name__ == '__main__':
    main()
