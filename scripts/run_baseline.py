"""Train two native 3DGS baselines, select on val, evaluate test once.
Requires the evaluation-only patch from patch_opensplat.py.
"""
import argparse
import csv
import hashlib
import json
import math
import re
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np


def metrics(directory, expected):
    rows = []
    for name in expected:
        stem = Path(name).stem
        gt_path = directory / (stem + '_gt.png')
        render_path = directory / (stem + '_render.png')
        gt = cv2.imread(str(gt_path))
        render = cv2.imread(str(render_path))
        if gt is None or render is None or gt.shape != render.shape:
            raise RuntimeError(f'Missing or mismatched evaluation pair: {stem}')
        x, y = gt.astype(np.float64) / 255, render.astype(np.float64) / 255
        mse = float(np.mean((x-y)**2))
        # RGB/channel-averaged SSIM: 11x11 Gaussian sigma=1.5, valid interior.
        blur = lambda a: cv2.GaussianBlur(a, (11,11), 1.5)
        mx, my = blur(x), blur(y)
        vx, vy = blur(x*x)-mx*mx, blur(y*y)-my*my
        cov = blur(x*y)-mx*my
        ssim_map = ((2*mx*my+.01**2)*(2*cov+.03**2))/((mx*mx+my*my+.01**2)*(vx+vy+.03**2))
        ssim = float(ssim_map[5:-5,5:-5].mean())
        psnr = -10*math.log10(max(mse,1e-15))
        comparison = directory / (stem + '_comparison.png')
        if not cv2.imwrite(str(comparison), np.concatenate([gt,render],axis=1)):
            raise RuntimeError('Cannot save comparison')
        rows.append({'view':name,'psnr':psnr,'ssim':ssim,'gt':str(gt_path),'render':str(render_path),'comparison':str(comparison)})
    if not rows:
        raise RuntimeError('Empty evaluation split')
    result = {'views':rows,'mean_psnr':float(np.mean([r['psnr'] for r in rows])), 'mean_ssim':float(np.mean([r['ssim'] for r in rows])),
              'metric_definition':'PSNR on 8-bit saved RGB full image, data range 1; SSIM channel mean, Gaussian 11x11 sigma 1.5, valid 5-pixel border crop; no masks or exposure alignment.'}
    (directory/'metrics.json').write_text(json.dumps(result,indent=2))
    return result


def run(command, log):
    started = time.perf_counter()
    with log.open('w') as stream:
        process = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT)
    elapsed = time.perf_counter()-started
    if process.returncode:
        raise RuntimeError(f'Command failed ({process.returncode}); inspect {log}')
    return elapsed


def main(args):
    binary = args.binary.resolve()
    data = args.data.resolve()
    output = args.output.resolve()
    if output.exists():
        raise RuntimeError('Use a new output directory; refusing to overwrite an experiment or repeat test evaluation')
    output.mkdir(parents=True)
    expected = {}
    for split in ('train','val','test'):
        frames = json.loads((data/split/'transforms.json').read_text())['frames']
        expected[split] = [Path(f['file_path']).name for f in frames]
    assert all(not(set(expected[a]) & set(expected[b])) for a,b in [('train','val'),('train','test'),('val','test')])
    point_hashes = {s:hashlib.sha256((data/s/'reconstruction.ply').read_bytes()).hexdigest() for s in expected}
    assert len(set(point_hashes.values())) == 1
    common = ['--num-iters',str(args.steps),'--num-downscales','0','--sh-degree','1',
              '--densify-from',str(args.steps+1),'--densify-until',str(args.steps+1),'--no-edge-guidance','--no-masks']
    if args.cpu:
        common += ['--cpu']
    config = {'trainer':'OpenSplat with evaluation-only patch','steps_per_candidate':args.steps,
              'candidate_ssim_weights':[0.0,0.2],'selection':'maximum validation mean PSNR; ties prefer first candidate',
              'counts':{s:len(v) for s,v in expected.items()},'initialization_sha256':point_hashes,
              'training_seed':42,'preparation_seed':2026,'fixed_gaussian_count':598,
              'densification':False,'common_arguments':common,'binary_sha256':hashlib.sha256(binary.read_bytes()).hexdigest()}
    (output/'config.json').write_text(json.dumps(config,indent=2))
    candidates = []
    for weight in config['candidate_ssim_weights']:
        dest = output / f'ssim-{weight:g}'
        dest.mkdir()
        model = dest/'model.ply'
        command = [str(binary),str(data/'train'),*common,'--ssim-weight',str(weight),'-o',str(model)]
        (dest/'command.json').write_text(json.dumps(command,indent=2))
        seconds = run(command,dest/'train.log')
        if not model.is_file():
            raise RuntimeError('Trainer returned without saving a model')
        losses = re.findall(r'Step (\d+): ([\d.eE+-]+)',(dest/'train.log').read_text())
        if len(losses) != args.steps or not all(math.isfinite(float(v)) for _,v in losses):
            raise RuntimeError('Missing steps or nonfinite losses')
        with (dest/'loss.csv').open('w') as f:
            writer=csv.writer(f);writer.writerow(['step','loss']);writer.writerows(losses)
        val = dest/'val'
        val.mkdir()
        eval_seconds = run([str(binary),str(data/'val'),*common,'--resume',str(model),'--eval-only',str(val)],dest/'val.log')
        result = metrics(val,expected['val'])
        candidate = {'ssim_weight':weight,'model':str(model),'train_seconds':seconds,'val_seconds':eval_seconds,
                     'val_mean_psnr':result['mean_psnr'],'val_mean_ssim':result['mean_ssim']}
        (dest/'timing.json').write_text(json.dumps(candidate,indent=2))
        candidates.append(candidate)
        print(json.dumps(candidate),flush=True)
    best = max(candidates,key=lambda c:c['val_mean_psnr'])
    # Persist selection BEFORE opening the test rendering path.
    (output/'selection.json').write_text(json.dumps({'candidates':candidates,'selected':best},indent=2))
    test = output/'test';test.mkdir()
    seconds = run([str(binary),str(data/'test'),*common,'--resume',best['model'],'--eval-only',str(test)],output/'test.log')
    result = metrics(test,expected['test'])
    result['render_seconds']=seconds
    (output/'test_summary.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--binary',type=Path,default=Path('.upstream/opensplat/build/opensplat'))
    p.add_argument('--data',type=Path,default=Path('data/derived/banana-opensplat'))
    p.add_argument('--output',type=Path,default=Path('outputs/banana-baseline'))
    p.add_argument('--steps',type=int,default=200)
    p.add_argument('--cpu',action='store_true')
    main(p.parse_args())
