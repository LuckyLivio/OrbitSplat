"""Original frame sampling endpoints, retained for existing local scripts."""
import json
from pathlib import Path
import re
import subprocess
import tempfile
import uuid

ROOT = Path(__file__).resolve().parent
FILTER = r'select=isnan(prev_selected_t)+gte(t-prev_selected_t\,1),scale=1280:1280:force_original_aspect_ratio=decrease,showinfo'


def import_frames(handler, name, length, *, preview_only):
    if not 0 < length <= 512 * 1024 * 1024:
        return handler.reply({'error': '视频须大于 0 且不超过 512 MiB'}, 413)
    suffix = Path(name).suffix.lower()
    if suffix not in ('.mp4', '.mov'):
        raise ValueError('仅支持 MOV / MP4')
    ident = uuid.uuid4().hex
    with tempfile.TemporaryDirectory() as temp:
        if preview_only:
            output = Path(temp)
            video = output / ('source' + suffix)
        else:
            output = ROOT / 'data/derived' / ident
            output.mkdir(parents=True)
            video = ROOT / 'data/videos' / (ident + suffix)
            video.parent.mkdir(parents=True, exist_ok=True)
        with video.open('wb') as file:
            while length:
                chunk = handler.rfile.read(min(length, 1024 * 1024))
                if not chunk:
                    raise ValueError('上传中断')
                file.write(chunk)
                length -= len(chunk)
        probe = subprocess.check_output(['ffprobe', '-v', 'error', '-show_streams', '-show_format',
                                         '-of', 'json', str(video)], timeout=30)
        metadata = json.loads(probe)
        command = ['ffmpeg', '-nostdin', '-hide_banner', '-i', str(video), '-vf', FILTER, '-fps_mode', 'vfr']
        if preview_only:
            command += ['-f', 'null', '-']
        else:
            (output / 'probe.json').write_bytes(probe)
            command += ['-frames:v', '120', str(output / '%04d.jpg')]
        result = subprocess.run(command, capture_output=True, text=True, timeout=180)
        if not preview_only:
            (output / 'decode.log').write_text(result.stderr)
        result.check_returncode()
        times = [float(item) for item in re.findall(r'pts_time:([-\d.]+)', result.stderr)]
        if preview_only:
            first = next(stream for stream in metadata['streams'] if stream['codec_type'] == 'video')
            return handler.reply(dict(width=first['width'], height=first['height'], frame_pts=times, decoded=len(times)))
        frames = [dict(url='/' + p.relative_to(ROOT).as_posix(), name=p.name,
                       timestamp=times[i] if i < len(times) else None)
                  for i, p in enumerate(sorted(output.glob('*.jpg')))]
        if not frames:
            raise ValueError('未解码出视频帧')
        (output / 'frames.json').write_text(json.dumps(frames))
        return handler.reply(dict(frames=frames, output=str(output)))
