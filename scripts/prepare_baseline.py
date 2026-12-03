"""Prepare fixed-pose banana data without reading the public reconstruction.ply."""
import argparse, hashlib, itertools, json
from pathlib import Path
import cv2
import numpy as np


def prepare(root, manifest_path, output, width):
    manifest = json.loads(manifest_path.read_text())
    transforms_path = root / 'transforms.json'
    assert hashlib.sha256(transforms_path.read_bytes()).hexdigest() == manifest['transforms_sha256']
    frames = {f['file_path']: f for f in json.loads(transforms_path.read_text())['frames']}
    output.mkdir(parents=True, exist_ok=True)
    cv2.setRNGSeed(manifest['seed'])
    prepared, features = {}, {}
    sift = cv2.SIFT_create(nfeatures=5000)
    for split, entries in manifest['splits'].items():
        prepared[split] = []
        for entry in entries:
            path = root / entry['file_path']
            assert hashlib.sha256(path.read_bytes()).hexdigest() == entry['sha256'], path
            f = frames[entry['file_path']]
            image = cv2.imread(str(path))
            assert image is not None, path
            h, w = image.shape[:2]
            assert (w, h) == (f['w'], f['h'])
            k = np.array([[f['fl_x'],0,f['cx']],[0,f['fl_y'],f['cy']],[0,0,1]], dtype=float)
            distortion = np.array([f.get(n,0) for n in ['k1','k2','p1','p2','k3']])
            image = cv2.undistort(image,k,distortion)
            height = round(h * width / w)
            image = cv2.resize(image,(width,height),interpolation=cv2.INTER_AREA)
            k[0] *= width/w
            k[1] *= height/h
            c2w = np.array(f['transform_matrix'],dtype=float)
            # Nerfstudio/OpenGL camera (+Y up, -Z forward) to OpenCV.
            c2w = c2w @ np.diag([1,-1,-1,1])
            w2c = np.linalg.inv(c2w)
            name = Path(entry['file_path']).stem + '.png'
            dest = output / split / name
            dest.parent.mkdir(exist_ok=True)
            assert cv2.imwrite(str(dest),image)
            record = {'name':name,'image':f'{split}/{name}','K':k.tolist(),'c2w':c2w.tolist(),'width':width,'height':height,'source':entry['file_path']}
            prepared[split].append(record)
            if split == 'train':
                kp, desc = sift.detectAndCompute(cv2.cvtColor(image,cv2.COLOR_BGR2GRAY),None)
                features[name] = (np.array([p.pt for p in kp]),desc,k,w2c,image)
    points, colors, observations, errors = [], [], [], []
    matcher = cv2.BFMatcher()
    for a,b in itertools.combinations(features,2):
        ka,da,ia,wa,imga = features[a]
        kb,db,ib,wb,imgb = features[b]
        if da is None or db is None: continue
        matches = [m for pair in matcher.knnMatch(da,db,k=2) if len(pair)==2 for m,n in [pair] if m.distance < .7*n.distance]
        if len(matches)<8: continue
        pa=np.array([ka[m.queryIdx] for m in matches]); pb=np.array([kb[m.trainIdx] for m in matches])
        projection_a=ia@wa[:3]; projection_b=ib@wb[:3]
        x=cv2.triangulatePoints(projection_a,projection_b,pa.T,pb.T).T
        good=np.abs(x[:,3])>1e-9
        x=x[:,:3]/np.where(good,x[:,3],1)[:,None]
        ha=np.column_stack([x,np.ones(len(x))])
        ca=ha@wa[:3].T; cb=ha@wb[:3].T
        ua=ca@ia.T; ub=cb@ib.T
        ea=np.linalg.norm(ua[:,:2]/np.maximum(ua[:,2:],1e-9)-pa,axis=1)
        eb=np.linalg.norm(ub[:,:2]/np.maximum(ub[:,2:],1e-9)-pb,axis=1)
        va=x-np.linalg.inv(wa)[:3,3]; vb=x-np.linalg.inv(wb)[:3,3]
        cosine=np.sum(va*vb,axis=1)/(np.linalg.norm(va,axis=1)*np.linalg.norm(vb,axis=1)+1e-12)
        good &= np.isfinite(x).all(axis=1)&(ca[:,2]>0)&(cb[:,2]>0)&(ea<1.5)&(eb<1.5)&(cosine<np.cos(np.deg2rad(1)))
        for j in np.flatnonzero(good):
            u,v=np.rint(pa[j]).astype(int); u2,v2=np.rint(pb[j]).astype(int)
            if not (0<=u<imga.shape[1] and 0<=v<imga.shape[0] and 0<=u2<imgb.shape[1] and 0<=v2<imgb.shape[0]): continue
            points.append(x[j]); colors.append((imga[v,u,::-1].astype(float)+imgb[v2,u2,::-1])/510)
            observations.append([a,b]); errors.append([float(ea[j]),float(eb[j])])
    if len(points)<100: raise RuntimeError(f'Insufficient verified training-only points: {len(points)}')
    np.savez_compressed(output/'initial_points.npz',xyz=np.array(points,dtype=np.float32),rgb=np.array(colors,dtype=np.float32))
    (output/'initial_observations.json').write_text(json.dumps({'pairs':observations,'reprojection_errors_pixels':errors}))
    (output/'cameras.json').write_text(json.dumps(prepared,indent=2))
    report={'scene_count':1,'counts':{k:len(v) for k,v in prepared.items()},'initial_points':len(points),'image_width':width,'source_manifest_sha256':hashlib.sha256(manifest_path.read_bytes()).hexdigest(),'public_point_cloud_read':False,'initialization':'SIFT ratio .7; fixed reference pose triangulation; positive depths; reprojection error <1.5px in both training views; angle >1 degree','max_reprojection_error_pixels':float(np.max(errors))}
    (output/'preparation.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,default=Path('data/public-sfm/banana'));p.add_argument('--split',type=Path,default=Path('experiments/banana/split.json'));p.add_argument('--output',type=Path,default=Path('data/derived/banana-baseline'));p.add_argument('--width',type=int,default=320)
    args=p.parse_args();prepare(args.source,args.split,args.output,args.width)
