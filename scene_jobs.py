"""Persistent, loopback-only video jobs. Training artifacts belong to a single scene."""
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid

from scripts.video_media import frame_filter, video_duration

ROOT = Path(__file__).resolve().parent
SCENES = ROOT / 'outputs/scenes'
SCENE_ID = r'[0-9a-f]{32}'
START_LOCK = threading.Lock()
STAGES = {'frames': 'extracting', 'export': 'exporting'}


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def save_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    temporary.replace(path)


def create_job(name, length, stream):
    name = Path(name).name
    suffix = Path(name).suffix.lower()
    if suffix not in {'.mp4', '.mov'}:
        raise ValueError('请选择 MOV 或 MP4 视频')
    if length <= 0:
        raise ValueError('上传的视频为空')
    SCENES.mkdir(parents=True, exist_ok=True)
    if length > shutil.disk_usage(SCENES).free:
        raise ValueError('本机可用空间不足以保存这段视频')
    scene = SCENES / uuid.uuid4().hex
    scene.mkdir()
    source = scene / ('source' + suffix)
    try:
        with source.open('xb') as output:
            remaining = length
            while remaining:
                chunk = stream.read(min(1024 * 1024, remaining))
                if not chunk:
                    raise ValueError('视频上传中断')
                output.write(chunk)
                remaining -= len(chunk)
        probe = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0',
                                '-show_streams', '-show_format', '-of', 'json', str(source)],
                               capture_output=True, check=True, text=True, timeout=90)
        metadata = json.loads(probe.stdout)
        video = next(iter(metadata['streams']), {})
        if not video.get('width'):
            raise ValueError('视频中没有可解码的画面')
        duration = video_duration(metadata, video)
        subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-ss', str(duration * 0.25),
                        '-i', str(source), '-map', '0:v:0', '-frames:v', '1', '-vf',
                        frame_filter(video, 600), '-update', '1',
                        str(scene / 'thumbnail.jpg')], capture_output=True, check=True, timeout=90)
        if not (scene / 'thumbnail.jpg').is_file():
            raise ValueError('无法读取视频预览帧')
        width, height = video['width'], video['height']
        rotation = next((s['rotation'] for s in video.get('side_data_list', []) if 'rotation' in s), 0)
        if abs(rotation) % 180 == 90:
            width, height = height, width
        save_json(scene / 'probe.json', metadata)
        save_json(scene / 'job.json', dict(id=scene.name, name=name, source=source.name,
                  created_at=time.time(), status='ready', duration=duration, width=width, height=height))
        return public_job(scene)
    except BaseException:
        shutil.rmtree(scene, ignore_errors=True)
        raise


def worker_alive(scene, pid):
    if not pid:
        return False
    # Validate identity as well as liveness after the web process restarts.
    proc = subprocess.run(['ps', '-p', str(pid), '-o', 'command='], capture_output=True, text=True)
    return 'reconstruct_video.py' in proc.stdout and str(scene) in proc.stdout


def public_job(scene):
    meta = read_json(scene / 'job.json')
    base = '/api/jobs/' + scene.name
    job = {key: value for key, value in meta.items() if key not in {'source', 'pid'}}
    job.update(thumbnail_url=base + '/thumbnail', camera_url=None, model_url=None)
    progress_file = scene / 'progress.json'
    if progress_file.is_file():
        progress = read_json(progress_file)
        stage = progress['stage']
        job.update(stage=STAGES.get(stage, stage), message=progress.get('message', ''),
                   completed_units=progress.get('current'), total_units=progress.get('total'),
                   unit=progress.get('unit'), elapsed_seconds=progress.get('elapsed_seconds'))
        total = progress.get('total')
        if total and progress.get('current') is not None:
            job['progress'] = min(100, round(100 * progress['current'] / total, 1))
        if stage in {'failed', 'completed'}:
            job['status'] = stage
        else:
            job['status'] = 'running'
    metrics = scene / 'metrics.json'
    if metrics.is_file() and (scene / 'camera.json').is_file() and (scene / 'model.ply').is_file():
        job.update(status='completed', stage='completed', camera_url=base + '/camera',
                   model_url=base + '/model.ply', metrics=read_json(metrics), progress=100)
    elif job['status'] in {'running', 'queued', 'completed'} and not worker_alive(scene, meta.get('pid')):
        job.update(status='failed', message='重建进程已结束，未生成完整产物。详情见本场景 worker.log。')
    return job


def list_jobs():
    jobs = [public_job(s) for s in SCENES.glob('*') if re.fullmatch(SCENE_ID, s.name)
            and (s / 'job.json').is_file()]
    return sorted(jobs, key=lambda j: j['created_at'], reverse=True)


def start_job(scene):
    with START_LOCK:
        job = public_job(scene)
        if job['status'] in {'queued', 'running', 'completed'}:
            return job
        if job['status'] != 'ready':
            raise RuntimeError('此场景已结束，可以重新导入视频开始新的重建')
        if any(item['status'] in {'queued', 'running'} for item in list_jobs()):
            raise RuntimeError('已有场景正在训练，请等它完成后再开始')
        meta = read_json(scene / 'job.json')
        python = ROOT / '.venv/bin/python'
        command = [str(python if python.is_file() else sys.executable), '-u',
                   str(ROOT / 'scripts/reconstruct_video.py'), '--video', str(scene / meta['source']),
                   '--scene', str(scene)]
        with (scene / 'worker.log').open('ab') as log:
            proc = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                    stdin=subprocess.DEVNULL, start_new_session=True)
        meta.update(status='queued', started_at=time.time(), pid=proc.pid)
        save_json(scene / 'job.json', meta)
        threading.Thread(target=proc.wait, daemon=True).start()
        return public_job(scene)
