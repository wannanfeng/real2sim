import json, os, hashlib, subprocess, time, concurrent.futures
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
hf=Path(os.environ.get("ROBO_HF",Path.home()/'.cache/auto-real2sim/real-robodojo-teleop-500'))
index={e['path']:e for e in json.load(open(ROOT/'source/shards.json'))}
r=json.load(open(ROOT/'source/episode.json'))
names=['meta/episodes/chunk-000/file-000.parquet','data/chunk-000/file-001.parquet','raw/episode_000390.parquet']+[k.rsplit('/',1)[0]+'/chunk-000/file-%03d.mp4'%r[k] for k in r if k.startswith('videos/') and ('_left/' in k or '_depth/' in k) and k.endswith('file_index')]
REV='648c6ea4ef64a3434be402fd9b149199053c3270'
CHUNK=8*1024*1024
def piece(arg):
    name,start,length=arg
    work=ROOT/'tmp'/index[name]['oid'];work.mkdir(exist_ok=True,parents=True)
    path=work/str(start)
    if path.exists() and path.stat().st_size==length:return path
    url=f'https://huggingface.co/datasets/se3labs/real-robodojo-teleop-500/resolve/{REV}/{name}'
    for i in range(9):
        proc=subprocess.run(['curl','--connect-timeout','14','--max-time','110','-fsSL','-r',f'{start}-{start+length-1}', '-o',str(path),url+('' if i==0 else f'?download=true&auto34={start}_{i}')])
        if proc.returncode==0 and path.stat().st_size==length:
            print(name,start,length,time.time(),flush=True)
            return path
        time.sleep(min(6,i+1))
    raise ValueError(arg)
for n in names:
    size=index[n]['size'];p=hf/n;expected=index[n]['lfs']['oid']
    p.parent.mkdir(exist_ok=True,parents=True)
    if p.exists():
        assert hashlib.file_digest(p.open('rb'),'sha256').hexdigest()==expected
        print('cached',n,flush=True)
        continue
    with concurrent.futures.ThreadPoolExecutor(5) as ex:
        parts=list(ex.map(piece,[(n,start,min(CHUNK,size-start)) for start in range(0,size,CHUNK)]))
    dst=ROOT/'tmp'/(index[n]['oid']+'.part')
    with dst.open('wb') as f:
        for part in parts:f.write(part.read_bytes())
    assert hashlib.file_digest(dst.open('rb'),'sha256').hexdigest()==expected
    if not p.exists():
        try:os.link(dst,p)
        except FileExistsError:pass
        except OSError:
            import shutil
            part=p.with_name(p.name+'.auto34.'+str(os.getpid()))
            shutil.copyfile(dst,part)
            if not p.exists():part.rename(p)
    assert hashlib.file_digest(p.open('rb'),'sha256').hexdigest()==expected
    print('verified',n,flush=True)
