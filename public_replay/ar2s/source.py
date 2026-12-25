"""Source verification for local public recordings. All positions and forces use SI."""
import json
import hashlib
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

PKG=Path(__file__).resolve().parent
VENDOR=PKG.parent/'vendor/i2rt'


def load(p):
    def reject(token):
        raise ValueError('Nonfinite JSON number '+token)
    with Path(p).open() as f:
        return json.load(f,parse_constant=reject)


def write(p,data):
    with Path(p).open('x') as f:
        json.dump(data,f,indent=2,allow_nan=False,default=lambda x:x.tolist())
        f.write('\n')


def sha(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def verified(root,key,index):
    item=root/key
    if not item.resolve().is_relative_to(root.resolve()) or key not in index or sha(item)!=index[key]:
        raise ValueError('Unregistered input or changed digest '+key)
    return item


def vendor():
    manifest=load(PKG/'robot-source.json')
    for k in manifest['files']:
        verified(VENDOR,k,manifest['files'])
    return manifest


def metadata(hf,task,ep):
    """Use a separate process for Arrow hosts that have an incompatible USD/NumPy ABI."""
    manifest=load(PKG/'dataset.json')
    fp=manifest['files']
    info=load(verified(hf,'meta/info.json',fp))
    lenses=load(verified(hf,'meta/cameras.json',fp))
    if info['fps']!=30 or info['features']['action']['shape']!=[14] or info['robot_type']!='yam_bimanual':
        raise ValueError('Unrecognized station or rate')
    def query(path,cols):
        env=os.environ.copy()
        if env.get('ARROW_PATH'):
            env['PYTHONPATH']=env['ARROW_PATH']
        code="""import pyarrow.parquet as pq,sys,json
tab=pq.read_table(sys.argv[1],columns=json.loads(sys.argv[2]),filters=[('episode_index','=',int(sys.argv[3]))])
print(json.dumps(tab.to_pydict(),allow_nan=False))"""
        return json.loads(subprocess.check_output([sys.executable,'-B','-c',code,str(path),
                                                   json.dumps(cols),str(ep)],env=env,text=True))
    streams=['topdown_left','wrist_left_left','wrist_right_left','topdown_depth']
    prefix='videos/observation.images.'
    keys=['episode_index','task_family','instruction','parameters','layout','length','data/file_index','data/chunk_index']
    keys+=[prefix+s+'/'+k for s in streams for k in ['file_index','chunk_index','from_timestamp']]
    table=query(verified(hf,'meta/episodes/chunk-000/file-000.parquet',fp),keys)
    if table['task_family']!=[f'ROBODOJO-REAL-{task:02d}']:
        raise ValueError('Wrong episode or task')
    m={k:v[0] for k,v in table.items()}
    shard="data/chunk-%03d/file-%03d.parquet"%(m['data/chunk_index'],m['data/file_index'])
    cols=['action','observation.state','observation.velocity','observation.effort','timestamp','frame_index']
    log=query(verified(hf,shard,fp),cols)
    n=m['length']
    arr={k:np.asarray(log[col],dtype='<f4') for k,col in zip(['action','q','v','effort','t'],cols)}
    if (log['frame_index']!=list(range(n)) or not np.allclose(arr['t'],np.arange(n)/30,atol=1e-5,rtol=0)
            or not all(a.shape==((n,) if k=='t' else (n,14)) and np.isfinite(a).all() for k,a in arr.items())):
        raise ValueError('Invalid source clock or channel shape')
    meta=dict(task=task,episode=ep,source=manifest['url'],revision=manifest['revision'],license=manifest['license'],
              author=manifest['creator'],instruction=m['instruction'],layout=json.loads(m['layout']),
              goal=json.loads(m['parameters']),frames=n,parquet=shard,parquet_sha=fp[shard],
              action_sha256=hashlib.sha256(arr['action'].tobytes()).hexdigest(),fps=30)
    cams=next(iter(lenses['stations'].values()))['cameras']
    meta['intrinsics']={k:v['views']['left'] for k,v in cams.items()}
    meta['streams']={}
    for s in streams:
        k=prefix+s
        file=k+"/chunk-%03d/file-%03d.mp4"%(m[k+'/chunk_index'],m[k+'/file_index'])
        meta['streams'][s]=dict(path=file,time_s=m[k+'/from_timestamp'],sha256=fp[file])
    return meta,arr


def frame(hf,source,k=0,depth=False):
    path=verified(hf,source['path'],{source['path']:source['sha256']})
    cmd=['ffmpeg','-nostdin','-loglevel','error','-ss',str(source['time_s']+k/30),'-threads','2',
         '-i',str(path),'-frames:v','1','-threads','1','-pix_fmt','gray16le' if depth else 'rgb24','-f','rawvideo','-']
    raw=subprocess.check_output(cmd)
    return np.frombuffer(raw,dtype='<u2' if depth else 'u1').reshape((360,640) if depth else (360,640,3))


def prepare(hf,task,ep,out):
    from PIL import Image
    out.mkdir(exist_ok=False,parents=True)
    meta,arr=metadata(hf,task,ep)
    write(out/'episode.json',meta)
    np.savez_compressed(out/'observed.npz',**arr)
    for s,src in meta['streams'].items():
        if not (hf/src['path']).is_file():
            continue
        if s.endswith('_depth'):
            np.save(out/'depth.npy',frame(hf,src,depth=True),allow_pickle=False)
        else:
            Image.fromarray(frame(hf,src)).save(out/(s+'.png'))
    return meta,arr
