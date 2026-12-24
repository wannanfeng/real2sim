"""Real2Sim adapter CLI. One isolated Toy Stacking task and one pinned demonstration."""
from pathlib import Path
import argparse,os,sys,re,subprocess,tempfile
ROOT=Path(__file__).resolve().parent
S=ROOT/'scripts/stack34'
def registry():return {(34,390):'Play Stacking Toy'}
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('request',nargs='?',help='Replay Task 34 episode 390')
    p.add_argument('--task',type=int);p.add_argument('--episode',type=int)
    p.add_argument('--mode',default='replay',choices=['check','construct','physics','replay','loop','console','test','custom','direct','measured','open','inspect','rest','compose','calibrate','prepare','trial'])
    p.add_argument('--gpu',type=int,default=int(os.environ.get('REPLAY_GPU','2')))
    p.add_argument('--trial',help='Archived trial label, e.g. R10')
    p.add_argument('--actions',type=Path);p.add_argument('--list',action='store_true')
    args=p.parse_args();reg=registry()
    if args.list:
        for (t,e),name in reg.items():print(f'{t}  #{e}  {name}')
        return
    if args.request:
        for key,expr in [('task',r'(?:task|task id)\s*0*(\d+)'),('episode',r'(?:episode|episode id|#|demo)\s*0*(\d+)')]:
            hit=re.search(expr,args.request,re.I)
            if hit:
                n=int(hit.group(1))
                if getattr(args,key) not in (None,n):p.error('conflicting '+key)
                setattr(args,key,n)
    if args.task not in (None,34) or args.episode not in (None,390):p.error('Only Task 34 episode 390 is installed.')
    m=args.mode
    if (m=='custom') != bool(args.actions):p.error('--mode custom requires --actions, other modes do not accept it.')
    if (m=='trial')!=bool(args.trial):p.error('--trial is required only in trial mode')
    if args.trial and args.trial not in {x.stem for x in (ROOT/'meta/trials').glob('*.json')}:p.error('Unknown trial')
    if args.gpu<0:p.error('GPU index must be nonnegative')
    print('Task 34  #390  Play Stacking Toy',m,flush=True)
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
    if Path(sys.executable).resolve().parent==Path('/usr/bin') and Path('/usr/lib/python3/dist-packages/numpy').is_dir():
        env['PYTHONPATH']='/usr/lib/python3/dist-packages'
    (ROOT/'tmp').mkdir(exist_ok=True)
    def process(cmd,environment=env):subprocess.run([str(v)for v in cmd],env=environment,cwd=ROOT,check=True)
    if m=='check':return process([sys.executable,S/'check.py'])
    if m=='compose':return process([sys.executable,S/'compose34.py',ROOT/'results/final'])
    if m=='prepare':
        child=env.copy();child['PYTHONPATH']=os.environ.get('ARROW_PATH',os.environ.get('PYTHONPATH',''))
        process([sys.executable,ROOT/'scripts/fetch.py'],child)
        process([sys.executable,S/'prepare.py',ROOT/'source','34','390'],child)
        return process([sys.executable,ROOT/'scripts/video_sources.py'])
    if m=='calibrate':
        # Run into a disposable replica so the frozen world and reference cannot be overwritten.
        import shutil
        dest=Path(tempfile.mkdtemp(prefix='calibration-',dir=ROOT/'tmp'))
        shutil.copytree(S,dest/'scripts/stack34')
        for name in ['assets','source']:(dest/name).symlink_to(ROOT/name,target_is_directory=True)
        (dest/'meta').mkdir()
        venv=os.environ.get('VISION_PYTHON',sys.executable)
        child=env.copy();child.pop('PYTHONPATH',None)
        for script in ('register','led','desk','landmarks','wrist','reference','geometry'):
            process([venv,dest/'scripts/stack34'/(script+'.py')],child)
        print('Calibration',dest);return
    parent=ROOT/'results/runs';parent.mkdir(exist_ok=True,parents=True)
    run=Path(tempfile.mkdtemp(prefix=m+'-',dir=parent));print('Output',run,flush=True)
    args2=['bash',str(ROOT/'scripts/sim.sh'),m,str(run),str(args.gpu),str(args.actions.resolve(strict=True)) if args.actions else '-']
    if m=='trial':args2[-1]=str(ROOT/'meta/trials'/(args.trial+'.json'))
    child=env.copy();child.pop('PYTHONPATH',None)
    if m=='console':return process(args2,child)
    log=run/'kit.log'
    with log.open('w') as stream:
        code=subprocess.run(args2,env=child,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT).returncode
    msg=log.read_text(errors='replace')
    if code or 'STACK_OK '+m not in msg:
        print(msg[-2200:],file=sys.stderr);raise SystemExit(f'Isaac run failed. See {log}')
    print('\n'.join(x for x in msg.splitlines() if x.startswith(('SOLVE','AUDIT','STACK_OK','ONLINE MATCH','REFERENCE MATCH','COOKED'))))
    if m in ('replay','loop'):
        folder=run/'final' if m=='loop' else run
        process([sys.executable,S/'compose34.py',folder])
    print('Done',run)
if __name__=='__main__':main()
