"""Isolated RoboDojo 21 / 277 adapter. Derived from the Real2Sim unified pipeline."""
from pathlib import Path
import argparse,datetime,os,re,subprocess,sys,tempfile
ROOT=Path(__file__).resolve().parent
S=ROOT/'scripts'
D=ROOT/'outputs'
def registry():return {(21,277):'Insert Tubes · Three handovers and two insertions'}
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('request',nargs='?',help='Replay Task 21 episode 277')
    parser.add_argument('--task',type=int)
    parser.add_argument('--episode',type=int)
    parser.add_argument('--mode',default='replay',choices=['check','construct','physics','replay','loop','console','test','custom','direct','measured','open','probe','fine','fetch'])
    parser.add_argument('--gpu',type=int,default=int(os.environ.get('REPLAY_GPU','1')))
    parser.add_argument('--actions',type=Path)
    parser.add_argument('--list',action='store_true')
    args=parser.parse_args();reg=registry()
    if args.list:
        for (task,ep),label in reg.items():print(f'{task:02}  #{ep}  {label}')
        return
    if args.request:
        for key,pattern in [('task',r'(?:task|task id)\s*0*(\d+)'),('episode',r'(?:episode|episode id|#|demo)\s*0*(\d+)')]:
            match=re.search(pattern,args.request,re.I)
            if match:
                num=int(match.group(1))
                if getattr(args,key)not in (None,num):parser.error('Conflicting '+key)
                setattr(args,key,num)
        if args.task is None:parser.error('Specify a task number or use --list')
    if args.task not in (None,21) or args.episode not in (None,277):parser.error('This adapter only supports Task 21 episode 277')
    m=args.mode
    if (m=='custom')!=bool(args.actions):parser.error('--actions is required and supported only in custom mode')
    if args.gpu<0:parser.error('GPU index must be nonnegative')
    print('Task 21 episode 277',reg[21,277],m,flush=True)
    (ROOT/'tmp').mkdir(exist_ok=True)
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',CUDA_VISIBLE_DEVICES=str(args.gpu),REPLAY_GPU=str(args.gpu),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',TMPDIR=str(ROOT/'tmp'))
    if Path(sys.executable).resolve().parent==Path('/usr/bin')and Path('/usr/lib/python3/dist-packages/numpy').exists():env['PYTHONPATH']='/usr/lib/python3/dist-packages'
    def local(script,*params,e=env):
        subprocess.run([sys.executable,'-u',str(S/script),*map(str,params)],env=e,cwd=ROOT,check=True)
    if m=='fetch':
        ee=env.copy()
        local('fetch.py',e=ee);return
    if m=='check':local('verify.py');return
    parent=D/'runs';parent.mkdir(exist_ok=True,parents=True)
    run=Path(tempfile.mkdtemp(prefix=m+'-',dir=parent))
    print('Output',run,flush=True)
    argv=[str(S/'runner.py'),m,str(run),str(args.gpu),str(args.actions.resolve(strict=True))if args.actions else '-']
    child=env.copy();child.pop('PYTHONPATH',None)
    if os.environ.get('ISAAC_PYTHON'):cmd=[os.environ['ISAAC_PYTHON'],'-u',*argv]
    else:cmd=[sys.executable,'-u',*argv]
    if m=='console':subprocess.run(cmd,env=child,check=True);return
    log=run/'kit.log'
    with log.open('w')as fp:ret=subprocess.run(cmd,env=child,stdout=fp,stderr=subprocess.STDOUT)
    messages=log.read_text(errors='replace')
    if ret.returncode or 'TUBES_OK '+m not in messages:
        print(messages[-1800:],file=sys.stderr);raise SystemExit(f'Isaac run failed. See {log}')
    print('\n'.join(x for x in messages.splitlines()if x.startswith(('SOLVE','TUBES_OK','ONLINE MATCH','REFERENCE MATCH'))))
    target=run/'final' if m=='loop' else run
    if m=='fine':local('finecheck.py',target)
    if m not in ('construct','probe','custom','fine'):
        local('audit.py',target)
        if m=='loop':local('audit.py',*map(lambda x:run/x,['open','direct','measured']));local('verify.py',str(run))
    if m in ('loop','replay'):
        local('video.py',target)
        print('Compare',target/'compare.mp4','Detail',target/'detail.mp4')
    print('Done',run)
if __name__=='__main__':main()
