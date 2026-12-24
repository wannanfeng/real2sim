"""Standalone Task 39 entry point. Run in an Isaac Sim Python environment."""
from pathlib import Path
import sys,os,tempfile,argparse,json,hashlib
root=Path(__file__).resolve().parent
def main():
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['check','construct','console','direct','measured','physics','replay','stiff','open','custom','test'])
    p.add_argument('--actions',type=Path)
    p.add_argument('--gpu',type=int,default=0)
    a=p.parse_args()
    if a.mode=='check':
        manifest=json.loads((root/'manifest.json').read_text())
        for rel,expected in manifest.items():
            if hashlib.sha256((root/rel).read_bytes()).hexdigest()!=expected:raise SystemExit('Modified '+rel)
        print('CHECK OK',len(manifest));return
    if a.mode=='custom':
        if not a.actions:p.error('--actions expects a N x 14 array')
        os.environ['CUSTOM39']=str(a.actions.resolve(strict=True))
    (root/'runs').mkdir(exist_ok=True)
    folder=tempfile.mkdtemp(prefix=a.mode+'-',dir=root/'runs')
    os.environ.update(RUN39=folder,REF39=str(root/'reference'),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='2')
    print('Run folder',folder,flush=True)
    sys.dont_write_bytecode=True;sys.argv=sys.argv[:1]
    import torch
    from isaacsim import SimulationApp
    app=SimulationApp(dict(headless=True,active_gpu=a.gpu,physics_gpu=a.gpu,multi_gpu=False,width=1280,height=720,
        renderer='RaytracedLighting',anti_aliasing=2,extra_args=['--/app/hangDetector/timeout=1800','--/app/asyncRendering=false']))
    try:
        import carb
        carb.settings.get_settings().set_bool('/physics/updateToUsd',False)
        sys.path.insert(0,str(root/'sim/core'))
        import replay39
        replay39.main(a.mode,app)
        print('TASK39 OK',a.mode,folder,flush=True)
    finally:app.close()
if __name__=='__main__':main()
