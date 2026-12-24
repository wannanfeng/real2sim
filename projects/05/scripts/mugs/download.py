"""Download selected original shards, using resumable byte ranges and Hub checksums."""
import hashlib,json,os,sys,threading,concurrent.futures as cf,time,subprocess
from pathlib import Path
import requests
project=Path(__file__).resolve().parents[2]
root=Path(os.environ.get('ROBO_HF',Path.home()/'.cache/auto-real2sim/real-robodojo-teleop-500'))
root.mkdir(parents=True,exist_ok=True)
os.chdir(root)
files=json.load(open(project/'data/shards.json'))
revision=json.load(open(project/'data/inputs.json'))['revision']
base=os.getenv('HF_ENDPOINT','https://huggingface.co')+'/datasets/se3labs/real-robodojo-teleop-500/resolve/'+revision+'/'
chunk=8*1024*1024
def verify(x,path):
    if not path.is_file() or path.stat().st_size!=x['size']: return False
    if 'lfs' in x: h=hashlib.sha256(); digest=x['lfs']['oid']
    else: h=hashlib.sha1(('blob %d\0'%x['size']).encode()); digest=x['oid']
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()==digest
def getpart(x,i):
    start=i*chunk; end=min(start+chunk,x['size'])-1
    dest=(project/'download05')/x['oid']/str(i)
    if dest.exists() and dest.stat().st_size==end+1-start:return dest
    dest.parent.mkdir(exist_ok=True,parents=True)
    for attempt in range(12):
        try:
            with locks[x['path']]:
                url,expires=urls.get(x['path'],('',0))
                if time.time()>expires:
                    url=base+x['path']
                    r=requests.get(url,stream=True,allow_redirects=False,timeout=20)
                    r.raise_for_status()
                    url=r.headers.get('Location',url)
                    if url.startswith('/'):url=requests.compat.urljoin(base,url)
                    r.close()
                    urls[x['path']]=url,time.time()+1200
            r=subprocess.run(['curl','-fsL','--connect-timeout','8','--max-time','45','--speed-time','10','--speed-limit','130000','--range',f'{start}-{end}','-o',str(dest)+'.tmp','-w','%{http_code}',url],capture_output=True)
            if r.returncode==0 and (r.stdout==b'206' or (start==0 and end==x['size']-1)) and Path(str(dest)+'.tmp').stat().st_size==end+1-start:
                Path(str(dest)+'.tmp').replace(dest)
                return dest
            if r.stdout in (b'403',b'401'): urls.pop(x['path'],None)
            if attempt>=2:print('retry',x['path'],i,attempt,r.returncode,r.stdout)
        except Exception as exc: print(type(exc).__name__,x['path'])
        time.sleep(min(attempt+1,10))
    raise RuntimeError((x['path'],i))
def fetch(x):
    p=Path(x['path'])
    if verify(x,p):return
    parts=[pool.submit(getpart,x,i) for i in range((x['size']+chunk-1)//chunk)]
    parts=[f.result() for f in parts]
    p.parent.mkdir(parents=True,exist_ok=True)
    temp=p.with_suffix('.task05-99.assembling')
    with temp.open('wb') as out:
        for q in parts:out.write(q.read_bytes())
    if not verify(x,temp):
        for q in parts:q.unlink()
        raise ValueError(str(p))
    temp.replace(p)
    for q in parts:q.unlink()
    print(time.strftime('%T'),'verified',x['size'],p)
if __name__=='__main__':
    locks={x['path']:threading.Lock() for x in files}
    urls={}
    errors=[]
    with cf.ThreadPoolExecutor(int(os.getenv('WORKERS',6))) as pool,cf.ThreadPoolExecutor(3) as jobs:
        for f in cf.as_completed([jobs.submit(fetch,x) for x in files]):
            try:f.result()
            except Exception as e:print('FAILED',e);errors.append(str(e))
    if errors:sys.exit(str(errors))
    print('OK',len(files),sum(x['size'] for x in files))
