"""Isolated Task 05 adapter to the Real2Sim pipeline. See README.md."""
from pathlib import Path
import argparse,os,re,subprocess,sys,tempfile
ROOT=Path(__file__).resolve().parent
S=ROOT/'scripts/mugs'
MODES='check prepare construct direct measured rest physics loop replay test custom hold open console compose'.split()
def registry():return {(5,99):'Hang Mugs · white 1 · pink 5'}
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('request',nargs='?',help='Replay Task 05 episode 99')
    parser.add_argument('--task',type=int);parser.add_argument('--episode',type=int)
    parser.add_argument('--mode',default='replay',choices=MODES)
    parser.add_argument('--gpu',type=int,default=int(os.environ.get('REPLAY_GPU','0')))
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
                if getattr(args,key) not in (None,num):parser.error('Conflicting '+key)
                setattr(args,key,num)
        if args.task is None:parser.error('Specify a task number or use --list')
    if args.task not in (None,5)or args.episode not in (None,99):parser.error('Only Task 05 episode 99 in this adapter')
    m=args.mode
    if (m=='custom')!=(args.actions is not None):parser.error('--mode custom requires --actions')
    if args.gpu<0:parser.error('GPU index must be nonnegative')
    print('Task 05 episode 99',reg[5,99],m,flush=True)
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',REPLAY_GPU=str(args.gpu),OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1')
    if Path(sys.executable).resolve().parent==Path('/usr/bin')and Path('/usr/lib/python3/dist-packages/numpy').is_dir():
        env['PYTHONPATH']='/usr/lib/python3/dist-packages'
    def local(script,*args2):
        subprocess.run([sys.executable,'-u',str(S/(script+'.py')),*map(str,args2)],cwd=ROOT,env=env,check=True)
    if m=='prepare':
        py=env.copy()
        for script,options in [('download',[]),('prepare',[str(ROOT/'data'),'5','99'])]:
            subprocess.run([sys.executable,'-u',str(S/(script+'.py'))]+options,cwd=ROOT,env=py,check=True)
        local('media05');return
    if m=='check':local('check');return
    if m=='compose':local('compose_review',ROOT/'outputs/final');return
    parent=ROOT/'outputs/runs';parent.mkdir(parents=True,exist_ok=True)
    run=Path(tempfile.mkdtemp(prefix=m+'-',dir=parent))
    print('Output',run,flush=True)
    args2=[str(S/'run.py'),m,str(run),str(args.gpu),str(args.actions.resolve(strict=True))if args.actions else '-']
    child=env.copy();child.pop('PYTHONPATH',None)
    if args.gpu==0:child['CUDA_VISIBLE_DEVICES']='0'
    if os.environ.get('ISAAC_PYTHON'):cmd=[os.environ['ISAAC_PYTHON'],'-u']+args2
    else:cmd=[sys.executable,'-u']+args2
    if m=='console':
        subprocess.run(cmd,env=child,cwd=ROOT,check=True);return
    log=run/'kit.log'
    with log.open('w')as f:ret=subprocess.run(cmd,env=child,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
    messages=log.read_text(errors='replace')
    if ret.returncode or 'MUGS_OK '+m not in messages:
        print(messages[-2000:],file=sys.stderr);raise SystemExit(f'Isaac run failed. See {log}')
    print('\n'.join(x for x in messages.splitlines() if x.startswith(('SOLVE','AUDIT','MUGS_OK','ONLINE MATCH','REFERENCE MATCH','INTERVENTIONS'))))
    folder=run/'final'if m=='loop'else run
    if m=='loop':
        for key in ['direct','measured','open','hold']:local('evaluate',run/key)
    if m not in ('rest','custom','construct'):local('evaluate',folder)
    if m in ('physics','replay','loop','test'):
        local('compare_review',folder);local('check',folder)
    if m in ('loop','replay'):local('compose_review',folder)
    print('Done',run)
if __name__=='__main__':main()
