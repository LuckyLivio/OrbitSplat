"""OrbitSplat local workbench, serving both the UI and its versioned capabilities."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit, parse_qs
import json
import mimetypes
import os
import re
import shutil
import subprocess

import banana_api
import scene_jobs
from legacy_import import import_frames

ROOT = Path(__file__).resolve().parent
JOB = rf'/api/jobs/({scene_jobs.SCENE_ID})'


class Handler(BaseHTTPRequestHandler):
    def reply(self, value, status=200):
        body = json.dumps(value, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def file(self, path):
        if not path.is_file():
            return self.reply({'error': '资源不存在'}, 404)
        self.send_response(200)
        self.send_header('Content-Type', mimetypes.guess_type(path.name)[0] or 'application/octet-stream')
        self.send_header('Content-Length', str(path.stat().st_size))
        self.send_header('Cache-Control', 'no-cache')
        self.end_headers()
        with path.open('rb') as stream:
            shutil.copyfileobj(stream, self.wfile, 1024 * 1024)

    def do_GET(self):
        self.dispatch('GET')

    def do_POST(self):
        self.dispatch('POST')

    def dispatch(self, method):
        parts = urlsplit(self.path)
        path = unquote(parts.path)
        try:
            host = self.headers.get('Host', '').partition(':')[0].lower()
            if host not in {'127.0.0.1', 'localhost'}:
                return self.reply({'error': '请使用本机工作台地址'}, 403)
            if method == 'POST':
                origin = self.headers.get('Origin')
                if origin and (urlsplit(origin).scheme != 'http' or urlsplit(origin).netloc != self.headers['Host']):
                    return self.reply({'error': '请从本机工作台发起请求'}, 403)
                return self.post(path, parse_qs(parts.query))
            return self.get(path)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except subprocess.CalledProcessError as exc:
            self.log_error('Media tool failed: %s', str(exc.stderr or '')[-1000:])
            self.reply({'error': '无法解码这段视频，请确认文件可正常播放'}, 422)
        except subprocess.TimeoutExpired:
            self.reply({'error': '读取视频超时'}, 422)
        except FileNotFoundError as exc:
            self.log_error('%s', exc)
            self.reply({'error': str(exc)}, 404)
        except (ValueError, KeyError) as exc:
            self.reply({'error': str(exc)}, 400)
        except RuntimeError as exc:
            self.reply({'error': str(exc)}, 409)
        except Exception as exc:
            self.log_error('Request failed: %s', repr(exc))
            self.reply({'error': '本机服务处理请求失败，请查看服务日志'}, 500)

    def post(self, path, params):
        if path == '/api/jobs':
            length = int(self.headers.get('Content-Length', '0'))
            job = scene_jobs.create_job(params.get('name', ['video.mov'])[0], length, self.rfile)
            return self.reply(job, 201)
        if match := re.fullmatch(JOB + '/start', path):
            return self.reply(scene_jobs.start_job(self.scene(match[1])), 202)
        if path in {'/api/import', '/api/test-upload'}:
            return import_frames(self, params.get('name', ['video.mp4'])[0],
                                 int(self.headers.get('Content-Length', '0')), preview_only=path == '/api/test-upload')
        return self.reply({'error': '未知的 API 路径或请求方法'}, 404)

    @staticmethod
    def scene(ident):
        scene = scene_jobs.SCENES / ident
        if not (scene / 'job.json').is_file():
            raise FileNotFoundError('场景不存在')
        return scene

    def get(self, path):
        if path == '/api/jobs':
            return self.reply(scene_jobs.list_jobs())
        if match := re.fullmatch(JOB + r'(?:/(model\.ply|camera|thumbnail))?', path):
            scene = self.scene(match[1])
            if match[2] is None:
                return self.reply(scene_jobs.public_job(scene))
            name = {'model.ply': 'model.ply', 'camera': 'camera.json', 'thumbnail': 'thumbnail.jpg'}[match[2]]
            return self.file(scene / name)
        if path == '/api/banana':
            try:
                return self.reply(banana_api.comparison())
            except FileNotFoundError as exc:
                return self.reply({'available': False, 'error': str(exc)}, 503)
        prefix = '/api/banana/assets/'
        if path.startswith(prefix):
            resource = banana_api.assets().get(path[len(prefix):])
            if resource:
                return self.file(resource)
        if path == '/api/status':
            weights = ROOT / 'weights/vggt-1b-model.pt'
            return self.reply(dict(service='OrbitSplat', api_version=1, geometry='per-scene',
                                   weight_bytes=weights.stat().st_size if weights.exists() else 0))
        if path == '/api/kitchen':
            return self.reply([dict(url='/' + p.relative_to(ROOT).as_posix(), name=p.name, timestamp=None)
                               for p in sorted((ROOT / 'data/sample/kitchen').glob('*.png'))])
        if path == '/':
            return self.file(ROOT / 'index.html')
        for directory in ('static', 'data/sample/kitchen', 'data/derived', 'data/public-sfm'):
            if path.startswith('/' + directory + '/'):
                target = (ROOT / path.lstrip('/')).resolve()
                if target.is_relative_to(ROOT / directory):
                    return self.file(target)
        return self.reply({'error': '找不到请求的资源'}, 404)


if __name__ == '__main__':
    os.chdir(ROOT)
    port = int(os.environ.get('PORT', 8766))
    with ThreadingHTTPServer(('127.0.0.1', port), Handler) as server:
        print(f'OrbitSplat · http://127.0.0.1:{port} · {ROOT}', flush=True)
        server.serve_forever()
