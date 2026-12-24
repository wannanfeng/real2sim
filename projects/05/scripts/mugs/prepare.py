"""Read a pinned local LeRobot recording and check its raw shards before extracting it."""
from pathlib import Path
import hashlib,json,os,subprocess,sys
import numpy as np,pyarrow.parquet as pq
ROOT=Path(__file__).resolve().parents[2]
HF=Path(os.environ.get('ROBO_HF',Path.home()/'.cache/auto-real2sim/real-robodojo-teleop-500'))
def prepare(dst,task,ep):
    dst.mkdir(parents=True,exist_ok=True)
    index={i['path']:i for i in json.loads((ROOT/'data/shards.json').read_text())}
    manifest={}
    def checked(name):
        p=HF/name
        expected=index[name]['lfs']['oid']
        with p.open('rb') as f: actual=hashlib.file_digest(f,'sha256').hexdigest()
        if actual!=expected:raise ValueError('bad shard '+name)
        manifest[name]=actual
        return p
    t=pq.read_table(checked('meta/episodes/chunk-000/file-000.parquet'),filters=[('episode_index','=',ep)])
    assert len(t)==1
    r=t.select([k for k in t.column_names if not k.startswith('stats/')]).to_pylist()[0]
    assert r['task_family']==f'ROBODOJO-REAL-{task:02d}'
    (dst/'episode.json').write_text(json.dumps(r,indent=2))
    n=r['length']
    df=pq.read_table(checked('data/chunk-%03d/file-%03d.parquet'%(r['data/chunk_index'],r['data/file_index'])),filters=[('episode_index','=',ep)])
    assert np.array_equal(df['frame_index'].to_numpy(),np.arange(n))
    values={key:np.array(df[col].to_pylist()) for key,col in zip('qavet',['observation.state','action','observation.velocity','observation.effort','timestamp'])}
    assert values['q'].shape==(n,14) and np.isfinite(values['a']).all()
    np.savez(dst/'obs.npz',**values)
    a=pq.read_table(checked('raw/episode_%06d.parquet'%ep))
    raw={}
    for arm in ['left','right']:
        ix=np.array(a['arm'].to_pylist())==arm
        for k in ['timestamp','position','velocity','effort']:
            raw[arm+'_'+k]=np.array(a[k].to_pylist())[ix]
    np.savez_compressed(dst/'raw.npz',**raw)
    for side in ['topdown','wrist_left','wrist_right']:
        for typ in ['left','depth']:
            cam=side+'_'+typ
            k='videos/observation.images.'+cam
            path=checked(k+'/chunk-%03d/file-%03d.mp4'%(r[k+'/chunk_index'],r[k+'/file_index']))
            depth=typ=='depth'
            shape=(n,360,640) if depth else (n,360,640,3)
            process=subprocess.run(['ffmpeg','-v','error','-ss',str(r[k+'/from_timestamp']),'-threads','2','-filter_threads','1','-i',str(path),'-frames:v',str(n),'-pix_fmt','gray16le' if depth else 'rgb24','-f','rawvideo','-'],stdout=subprocess.PIPE,check=True)
            arr=np.frombuffer(process.stdout,dtype='<u2' if depth else 'u1').reshape(shape)
            np.save(dst/(cam+'.npy'),arr)
            print(cam,shape,flush=True)
    (dst/'inputs.json').write_text(json.dumps(dict(revision=json.loads((ROOT/'data/inputs.json').read_text())['revision'],sha256=manifest),indent=2))
if __name__=='__main__':prepare(Path(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]))
