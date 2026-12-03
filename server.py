from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from pathlib import Path
import json, mimetypes, subprocess, uuid, urllib.parse, os, re, tempfile, csv
ROOT=Path(__file__).resolve().parent
LOCAL=ROOT.parents[2]
EXP=LOCAL/'outputs/banana-init-ab'
DATA=LOCAL/'data/derived/banana-opensplat'
def safe_file(path):
    p=Path(path).resolve()
    return p if p.is_file() and (p.is_relative_to(ROOT) or p.is_relative_to(LOCAL)) else None
class Handler(BaseHTTPRequestHandler):
    def reply(self, value, status=200):
        body=json.dumps(value,ensure_ascii=False).encode(); self.send_response(status); self.send_header('Content-Type','application/json'); self.send_header('Cache-Control','no-store'); self.end_headers(); self.wfile.write(body)
    def do_GET(self):
        path=urllib.parse.unquote(urllib.parse.urlsplit(self.path).path)
        if path=='/api/kitchen': return self.reply([{'url':'/'+str(p.relative_to(ROOT)), 'name':p.name,'timestamp':None} for p in sorted((ROOT/'data/sample/kitchen').glob('*.png')) if p.stat().st_size])
        if path=='/api/banana':
            try:
                scores=list(csv.DictReader((ROOT/'experiments/banana/results/vggt-init-scores.csv').open()))
                assets={}
                for frame in ('frame_00008','frame_00015'):
                    assets[frame]={'truth':DATA/'test/images'/f'{frame}.png'}
                    for arm in ('A','B'):
                        base=EXP/'runs/seed-42'/arm/'test'/frame
                        assets[frame][arm]=base.with_name(base.name+'_render.png')
                valid=all(safe_file(p) for items in assets.values() for p in items.values())
                models={arm:EXP/'runs/seed-42'/arm/'model.ply' for arm in ('A','B')}
                if not valid or not all(safe_file(p) for p in models.values()): return self.reply({'available':False,'reason':f'实验资产不完整：请检查 {EXP} 和 {DATA}/test/images'},503)
                transforms=json.loads((DATA/'train/transforms.json').read_text())
                cameras=[f for f in transforms['frames'] if f['file_path'].endswith('frame_00001.png')]
                metrics={frame:{} for frame in assets}
                for row in scores:
                    if row['seed']=='42' and row['split']=='test': metrics[Path(row['view']).stem][row['arm']]={'psnr':float(row['psnr']),'ssim':float(row['ssim'])}
                return self.reply({'available':True,'seed':42,'frames':{k:{name:'/api/file/'+p.relative_to(LOCAL).as_posix() for name,p in v.items()} for k,v in assets.items()},'models':{k:'/api/file/'+p.relative_to(LOCAL).as_posix() for k,p in models.items()},'metrics':metrics,'camera':cameras[0] if cameras else None})
            except Exception as e: return self.reply({'available':False,'reason':f'读取 Banana 资产失败：{e}'},503)
        if path.startswith('/api/file/'):
            rel=urllib.parse.unquote(path[len('/api/file/'):]); target=safe_file(LOCAL/rel)
            if not target: return self.send_error(404)
            self.send_response(200); self.send_header('Content-Type',mimetypes.guess_type(target.name)[0] or 'application/octet-stream'); self.send_header('Cache-Control','no-store'); self.send_header('Access-Control-Allow-Origin','*'); self.end_headers(); self.wfile.write(target.read_bytes()); return
        if path=='/api/status':
            p=ROOT/'weights/vggt-1b-model.pt'; return self.reply({'weight_bytes':p.stat().st_size if p.exists() else 0,'geometry':'not_run'})
        target=(ROOT/('index.html' if path=='/' else path.lstrip('/'))).resolve()
        if not (path=='/' or path.startswith(('/static/','/data/sample/kitchen/','/data/derived/'))) or not target.is_relative_to(ROOT) or not target.is_file(): return self.send_error(404)
        self.send_response(200); self.send_header('Content-Type',mimetypes.guess_type(target.name)[0] or 'application/octet-stream'); self.end_headers(); self.wfile.write(target.read_bytes())
    def do_POST(self):
        parsed=urllib.parse.urlsplit(self.path)
        if parsed.path=='/api/import':
            try:
                length=int(self.headers.get('Content-Length','0'))
                if not 0<length<=512*1024*1024: return self.reply({'error':'视频须小于 512 MiB'},413)
                name=urllib.parse.parse_qs(parsed.query).get('name',['video.mp4'])[0]; suffix=Path(name).suffix.lower()
                if suffix not in ('.mp4','.mov'): return self.reply({'error':'仅支持 MOV / MP4'},400)
                ident=uuid.uuid4().hex; out=ROOT/'data/derived'/ident; out.mkdir(parents=True)
                video=ROOT/'data/videos'/(ident+suffix); video.parent.mkdir(parents=True,exist_ok=True)
                with video.open('wb') as f:
                    remaining=length
                    while remaining:
                        chunk=self.rfile.read(min(1024*1024,remaining))
                        if not chunk: raise ValueError('上传中断')
                        f.write(chunk); remaining-=len(chunk)
                probe=subprocess.run(['ffprobe','-v','error','-show_streams','-show_format','-of','json',str(video)],capture_output=True,text=True,check=True,timeout=30); metadata=json.loads(probe.stdout)
                (out/'probe.json').write_text(json.dumps(metadata,indent=2))
                result=subprocess.run(['ffmpeg','-hide_banner','-i',str(video),'-vf',"select=isnan(prev_selected_t)+gte(t-prev_selected_t\\,1),scale=1280:1280:force_original_aspect_ratio=decrease,showinfo",'-fps_mode','vfr','-frames:v','120',str(out/'%04d.jpg')],capture_output=True,text=True,timeout=180)
                (out/'decode.log').write_text(result.stderr)
                if result.returncode: raise ValueError('FFmpeg 解码失败，请查看本地 decode.log')
                times=[float(t) for t in re.findall(r'pts_time:([-\d.]+)',result.stderr)]
                frames=[{'url':'/'+str(p.relative_to(ROOT)), 'name':p.name,'timestamp':times[i] if i<len(times) else None} for i,p in enumerate(sorted(out.glob('*.jpg')))]
                if not frames: raise ValueError('未解码出视频帧')
                (out/'frames.json').write_text(json.dumps(frames)); return self.reply({'frames':frames,'output':str(out)})
            except Exception as e: return self.reply({'error':str(e)},400)
        if parsed.path=='/api/test-upload':
            try:
                length=int(self.headers.get('Content-Length','0'))
                if length<=0 or length>512*1024*1024: return self.reply({'error':'invalid size'},413)
                suffix=Path(urllib.parse.parse_qs(parsed.query).get('name',['video.mp4'])[0]).suffix.lower()
                if suffix not in ('.mov','.mp4'): return self.reply({'error':'invalid type'},400)
                with tempfile.NamedTemporaryFile(suffix=suffix) as f:
                    remaining=length
                    while remaining:
                        chunk=self.rfile.read(min(1024*1024,remaining))
                        if not chunk: raise ValueError('truncated')
                        f.write(chunk); remaining-=len(chunk)
                    f.flush(); meta=json.loads(subprocess.run(['ffprobe','-v','error','-show_streams','-show_format','-of','json',f.name],capture_output=True,text=True,check=True).stdout)
                    result=subprocess.run(['ffmpeg','-hide_banner','-i',f.name,'-vf',"select=isnan(prev_selected_t)+gte(t-prev_selected_t\\,1),scale=1280:1280:force_original_aspect_ratio=decrease,showinfo",'-fps_mode','vfr','-f','image2pipe','-vcodec','mjpeg','pipe:1'],capture_output=True,timeout=60,check=True)
                    times=[float(t) for t in re.findall(rb'pts_time:([-\d.]+)',result.stderr)]; return self.reply({'width':meta['streams'][0]['width'],'height':meta['streams'][0]['height'],'frame_pts':times,'decoded':len(times)})
            except Exception as e: return self.reply({'error':str(e)},400)
        return self.send_error(404)
if __name__=='__main__':
    print(f'OrbitSplat ready · {ROOT} · banana assets: {EXP}',flush=True); ThreadingHTTPServer(('127.0.0.1',int(os.environ.get('PORT','8766'))),Handler).serve_forever()
