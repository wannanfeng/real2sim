"""Unified CLI for registered Real2Sim task adapters. Natural-language prompts are handled by Codex."""
from pathlib import Path
import argparse,datetime,os,re,subprocess,sys,tempfile
ROOT=Path(__file__).resolve().parent
S=ROOT/'scripts/real2sim'
SKILL=ROOT/'real2sim-replay'
DYNAMIC_EXAMPLES={(5,99):SKILL/'assets/dynamics/task05_99.json'}

def check_dynamics(args,parser,task,episode):
    spec=args.dynamics_spec or DYNAMIC_EXAMPLES.get((task,episode))
    if not spec:
        parser.error('Supply --dynamics-spec or run the offline example with --task 5 --episode 99')
    tool=SKILL/'scripts/audit_dynamics.py'
    if not (tool.is_file() and spec.is_file()):
        parser.error('Dynamic checks require the real2sim-replay v4 tool and a readable JSON plan')
    out=args.out
    if out is None:
        parent=ROOT/'outputs/dynamics'
        parent.mkdir(parents=True,exist_ok=True)
        out=Path(tempfile.mkdtemp(prefix='audit-',dir=parent))
    cmd=[sys.executable,str(tool),str(spec),'--out',str(out)]
    for flag,value in [('--task',task),('--episode',episode),('--candidate',args.candidate)]:
        if value is not None:cmd += [flag,str(value)]
    if args.strict:cmd.append('--strict')
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    if Path(sys.executable).resolve().parent==Path('/usr/bin') and Path('/usr/lib/python3/dist-packages/scipy').is_dir():
        env['PYTHONPATH']='/usr/lib/python3/dist-packages'
    raise SystemExit(subprocess.run(cmd,env=env).returncode)

def registry():
    data={(17,170):'Press By Number'}
    if (ROOT/'scripts/cover13/run_cover.py').is_file():data[13,130]='Cover Blocks'
    if (ROOT/'scripts/wire20/run_wire.py').is_file():data[20,238]='Plug In Charger · flexible cord'
    if (ROOT/'scripts/wire20b/run_wire.py').is_file():data[20,238]='Plug In Charger · flexible cord and stable insertion'
    if (ROOT/'run39c.sh').is_file() or (ROOT/'projects/39/run.py').is_file():data[39,487]='Classify Objects By Language · C'
    for t,e in ((17,180),(17,197),(39,486)):
        if (ROOT/f"examples/experiment/{t}-{e}/inputs.json").is_file():
            data[t,e]="Press By Number (transfer)" if t==17 else "Classify Objects By Language (transfer)"
    return data
def score_run(task,episode,mode,folder,strict=False):
    cmd=[os.environ.get("R2S_VERIFY_PYTHON",sys.executable),"-m","experiments.postflight",
         "--task",str(task),"--episode",str(episode),"--run",str(folder.resolve()),"--mode",mode]
    if strict:cmd+=["--strict"]
    ret=subprocess.run(cmd,cwd=ROOT)
    if ret.returncode:raise SystemExit(ret.returncode)

def transfer_run(t,ep,m,args,env):
    parent=ROOT/"outputs/experiments"/f"{t}-{ep}"
    parent.mkdir(exist_ok=True,parents=True)
    run=Path(tempfile.mkdtemp(prefix=m+"-",dir=parent)).resolve()
    print("Output",run,flush=True)
    cmd=["-u","-m","experiments.transfer",f"{t}-{ep}",m,str(run),"--gpu",str(args.gpu),
         "--geometry",args.watch_geometry]
    if args.pad_probe:cmd.append("--pad-probe")
    child=env.copy()
    child.pop("PYTHONPATH",None)
    existing=ROOT.parent/"RoboLab/activate_robolab.sh"
    if child.get("ISAAC_PYTHON"):
        cmd=[child["ISAAC_PYTHON"]]+cmd
    elif existing.exists():
        cmd=["bash","-c",'set -e; source "$1"; cd "$2"; shift 2; exec python "$@"',"trial",str(existing),str(ROOT)]+cmd
    else:cmd=[sys.executable]+cmd
    log=run/"kit.log"
    with log.open("x") as f:
        ret=subprocess.run(cmd,cwd=ROOT,env=child,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
    if ret.returncode or f"TRIAL_COMPLETE {t}-{ep} {m}" not in log.read_text(errors="replace"):
        raise SystemExit(f"Trial failed. See {log}")
    score_run(t,ep,m,run,args.strict)
    print("Done",run,flush=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__, epilog="Additional commands: study, experiment, verify-run, priors, regression. Use the subcommand followed by --help.")
    parser.add_argument('request',nargs='?',help='e.g. Replay Task 17 episode 170')
    parser.add_argument('--watch-geometry',choices=['legacy','cases','cases-and-tips','housing-4','housing-8'],default=None,
                        help='Explicit Task 39 geometry intervention, recorded in the trial metadata')
    parser.add_argument('--pad-probe',action='store_true',help='Task 39 sensitivity probe using the prior center')
    parser.add_argument('--task',type=int)
    parser.add_argument('--budget',type=int,help='Maximum repair interventions per role, zero for diagnostics only')
    parser.add_argument('--backend',choices=['python','codex'],help='Source-driven choices or supervised Codex repair choices')
    parser.add_argument('--episode',type=int)
    parser.add_argument('--mode',default='replay',choices=['check','dynamics','construct','physics','replay','loop','console','test','custom','direct','measured','skip','stiff','open','home','soft','probe'])
    parser.add_argument('--dynamics-spec',type=Path,help='offline JSON plan for dynamics or an additional audit after check')
    parser.add_argument('--out',type=Path,help='directory for dynamic reports')
    parser.add_argument('--strict',action='store_true',help='fail on missing evidence, incomplete construction or rejected CRF')
    parser.add_argument('--candidate',help='restrict strict verdict to a run ID in the plan')
    parser.add_argument('--gpu',type=int,default=int(os.environ.get('REPLAY_GPU','0')))
    parser.add_argument('--revision',choices=['stable','original'],help='Task 20 #238, default stable when present')
    parser.add_argument('--actions',type=Path)
    parser.add_argument('--no-render',action='store_true',help='Task 17 loop without RTX frames or comparison movies')
    parser.add_argument('--legacy-adapter',action='store_true',help='Explicitly run historical motion adapters outside v12')
    parser.add_argument('--environment',type=Path,help='One evidence-based, constant reset manifest for strict replay')
    parser.add_argument('--nominal',action='store_true',help='Replay before environment calibration')
    parser.add_argument('--list',action='store_true')
    args=parser.parse_args();reg=registry()
    if args.list:
        from v11.evidence import TASKS
        for t,eps in TASKS.items():print(f'{t:02}  strict-state  {eps}')
        print('Historical adapters and offline examples')
        for (task,ep),label in reg.items():print(f'{task:02}  #{ep}  {label}')
        for (task,ep),spec in DYNAMIC_EXAMPLES.items():
            if spec.is_file():print(f'{task:02}  #{ep}  --mode dynamics (offline example only)')
        return
    if args.request:
        for key,pattern in [('task',r'(?:task|task id|\u4efb\u52a1)\s*0*(\d+)'),('episode',r'(?:episode|episode id|#|demo|\u7b2c|\u793a\u8303)\s*0*(\d+)')]:
            match=re.search(pattern,args.request,re.I)
            if match:
                num=int(match.group(1))
                if getattr(args,key) not in (None,num):parser.error('Conflicting '+key)
                setattr(args,key,num)
        if args.task is None:parser.error('Specify a task number or use --list')
    if not args.legacy_adapter and args.mode in ("replay","physics","measured","loop","construct"):
        from v11.evidence import TASKS
        from v16.admission.entry import dispatch
        t=args.task
        if t is None:
            t=next((t for t,eps in TASKS.items() if args.episode in eps),17)
        if t not in TASKS or (args.episode is not None and args.episode not in TASKS[t]):
            parser.error("No strict-state adapter for that episode. Use --list. Historical workflows require --legacy-adapter.")
        if args.actions or args.pad_probe or args.watch_geometry or args.revision or args.candidate or args.dynamics_spec:
            parser.error("Motion and geometry overrides are unavailable for strict recorded playback")

        ep=args.episode if args.episode is not None else TASKS[t][0]
        parent=ROOT/"outputs"/"strict"
        if not args.out:parent.mkdir(parents=True,exist_ok=True)
        out=args.out or Path(tempfile.mkdtemp(prefix=f"{t:02}-{ep}-",dir=parent))
        command=["repair" if args.mode in ("loop","replay") else "replay","--task",str(t),"--episode",str(ep),"--gpu",str(args.gpu),"--out",str(out)]
        if args.budget is not None:command.extend(["--budget",str(args.budget)])
        if args.backend:command.extend(["--backend",args.backend])
        if args.environment:command.extend(["--environment",str(args.environment)])
        if args.nominal:command.append("--nominal")
        if args.mode=="replay" and not args.no_render:command.append("--usd")
        if args.strict:command.append("--require-pass")
        print("Measured-state",command[0],t,ep,out,flush=True)
        raise SystemExit(dispatch(command))
    if args.environment or args.nominal:parser.error("Registration flags require strict replay")
    if args.no_render and (args.mode!='loop' or args.task!=17):
        parser.error('--no-render requires --task 17 --mode loop')
    if args.candidate is not None and not args.strict:parser.error('--candidate requires --strict')
    if args.mode=='dynamics':
        if args.revision or args.actions:parser.error('offline dynamics reads only the declared signals')
        check_dynamics(args,parser,args.task,args.episode)
    if args.dynamics_spec and (args.mode!='check' or args.task is None or args.episode is None):
        parser.error('use --mode dynamics or --mode check --task N --episode E with --dynamics-spec')
    if not args.dynamics_spec and args.out:
        parser.error('use --mode dynamics or provide --dynamics-spec for check')
    if args.task is None and args.episode is None:args.task=17
    if args.episode is None and args.task in (17,39):
        args.episode={17:170,39:487}[args.task]
    matches=[k for k in reg if args.task in (None,k[0]) and args.episode in (None,k[1])]
    if len(matches)!=1:parser.error('No adapter matches this task and episode. Use --list to see registered pairs.')
    t,ep=matches[0];m=args.mode
    if t!=20 and args.revision:parser.error('--revision applies to Task 20 only')
    if m=='custom' and not args.actions:parser.error('--mode custom requires --actions')
    if args.actions and m!='custom':parser.error('--actions only applies to --mode custom')
    if not 0<=args.gpu:parser.error('GPU index must be nonnegative')
    print('Task',t,'episode',ep,reg[t,ep],m,flush=True)
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',REPLAY_GPU=str(args.gpu),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    if args.no_render:env['R2S_PRESS_HEADLESS']='1'
    else:env.pop('R2S_PRESS_HEADLESS',None)
    if Path(sys.executable).resolve().parent==Path('/usr/bin') and Path('/usr/lib/python3/dist-packages/numpy').is_dir():
        # On this server the system scipy is built against Debian numpy, not /usr/local numpy.
        env['PYTHONPATH']='/usr/lib/python3/dist-packages'
    if m=='home' and t not in (13,20):parser.error('home applies to Task 13 and Task 20')
    if m in ('soft','probe') and t!=20:parser.error('soft and probe apply to Task 20 only')
    if (args.watch_geometry or args.pad_probe) and (t!=39 or m not in ("physics","replay","construct","measured","direct","open","stiff")):
        parser.error("Watch interventions require a Task 39 experiment mode.")
    if (t,ep) in ((17,180),(17,197),(39,486)) or (t==39 and m in ("construct","physics","replay","measured","direct","open","stiff")):
        if (t,ep)!=(39,487) and m not in ("physics","measured","direct","replay"):
            parser.error("Transfer episodes support physics, measured, direct or replay.")
        args.watch_geometry=args.watch_geometry or 'legacy'
        transfer_run(t,ep,m,args,env)
        return
    if t==39:
        if m in ('loop','skip'):parser.error('39/487 does not provide loop or skip.')
        if (ROOT/"run39c.sh").exists():
            cmd=["bash",str(ROOT/"run39c.sh"),m]
            if args.actions:cmd.append(str(args.actions.resolve(strict=True)))
        else:
            interpreter = sys.executable if m=='check' else os.environ.get('ISAAC_PYTHON',sys.executable)
            cmd=[interpreter,str(ROOT/'projects/39/run.py'),m,'--gpu',str(args.gpu)]
            if args.actions:cmd+=['--actions',str(args.actions.resolve(strict=True))]
        if m!='check':env.pop('PYTHONPATH',None)
        env["R2S_PIPELINE_VERIFY"]="1"
        proc=subprocess.Popen(cmd,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                              text=True,errors="replace",bufsize=1)
        output=None
        for line in proc.stdout:
            if line.startswith(("Run folder ","Output: ")):
                output=Path(line.split(" ",2)[-1].strip() if line.startswith("Run folder ") else line[8:].strip())
            print(line,end="",flush=True)
        if proc.wait():raise SystemExit(proc.returncode)
        if m not in ("check","console","custom"):
            if not output:raise RuntimeError("Missing Task 39 output path")
            score_run(t,ep,m,output,args.strict)
        if args.dynamics_spec:check_dynamics(args,parser,t,ep)
        return
    if t==13 and m in ('skip','stiff'):parser.error('use --mode open for 13/130')
    if t==17 and m=='open':parser.error('use --mode skip for 17/170')
    if t==20:
        stable=(args.revision=='stable' or (not args.revision and (ROOT/'scripts/wire20b/run_wire.py').is_file()))
        suffix='wire20b' if stable else 'wire20'
        scripts=ROOT/'scripts'/suffix
        d=ROOT/'outputs'/(suffix+'_238')
        if not (scripts/'run_wire.py').is_file():parser.error('This revision requires the corresponding full project or archive.')
        print('Revision','stable' if stable else 'original',flush=True)
        check,runner,compose,marker='verify20.py','run_wire.py','compose20.py','WIRE_OK'
    elif t==13:
        scripts=ROOT/'scripts/cover13'
        d=ROOT/'outputs/cover13_130'
        check,runner,compose,marker='validate13.py','run_cover.py','compose13.py','COVER_OK'
    else:
        scripts=S
        d=ROOT/'outputs/press17_170'
        check,runner,compose,marker='validations.py','run_press.py','compose.py','PRESS_OK'
    if m=='check':
        subprocess.run([sys.executable,str(scripts/check)],env=env,check=True)
        if args.dynamics_spec:check_dynamics(args,parser,t,ep)
        return
    parent=d/'runs';parent.mkdir(parents=True,exist_ok=True)
    run=Path(tempfile.mkdtemp(prefix=m+'-',dir=parent))
    print('Output',run,flush=True)
    args2=[str(scripts/runner),m,str(run),str(args.gpu),str(args.actions.resolve(strict=True))if args.actions else '-']
    child_env=env.copy();child_env.pop('PYTHONPATH',None)
    if os.environ.get('ISAAC_PYTHON'):cmd=[os.environ['ISAAC_PYTHON'],'-u']+args2
    elif (ROOT.parent/'RoboLab/activate_robolab.sh').exists():
        cmd=['bash','-c','set -e;source "$1";shift;exec python -u "$@"','replay',
             str(ROOT.parent/'RoboLab/activate_robolab.sh')]+args2
    else:cmd=[sys.executable,'-u']+args2
    if m=='console':
        subprocess.run(cmd,env=child_env,check=True)
        return
    log=run/'kit.log'
    with log.open('w')as f:
        ret=subprocess.run(cmd,env=child_env,stdout=f,stderr=subprocess.STDOUT)
    messages=log.read_text(errors='replace')
    if ret.returncode or marker+' '+m not in messages:
        candidate=run/'final' if m=='loop' else run
        if m not in ('custom','home','probe') and (candidate/'substeps.npz').is_file() and not (t==20 and not stable):
            print('Checking available evidence from the failed adapter process.',flush=True)
            score_run(t,ep,m,candidate,False)
        print(messages[-2000:],file=sys.stderr)
        raise SystemExit(f'Isaac run failed. See {log}')
    print('\n'.join(x for x in messages.splitlines() if x.startswith(('SOLVE','AUDIT',marker,'ONLINE MATCH','REFERENCE MATCH','INTERVENTIONS'))))
    if m not in ('custom','console','home','probe') and not (t==20 and not stable):
        if m=="loop":
            for d in sorted(run.iterdir()):
                if (d.name not in ("home","final") and (d/"substeps.npz").is_file()
                        and (d/"construction.usdc").is_file() and (d/"config.json").exists()):
                    score_run(t,ep,d.name,d,False)
        score_run(t,ep,m,run/'final' if m=='loop' else run,args.strict)
    else:
        print('No matching CRF protocol for this control or legacy adapter.')
    if m in ('loop','replay') and not args.no_render:
        folder=run/'final' if m=='loop' else run
        subprocess.run([sys.executable,str(scripts/compose),str(folder)],check=True,env=env)
        print('Compare',folder/'compare.mp4')
        if t==20 and stable:
            subprocess.run([sys.executable,str(scripts/'close20.py'),str(folder)],check=True,env=env)
            print('Insertion',folder/'twist.mp4')
            if m=='loop':
                for loc,job in [(run,'cable'),(run,'controls'),(run,'probe'),(run/'home','home')]:
                    subprocess.run([sys.executable,str(scripts/compose),str(loc),job],check=True,env=env)
                subprocess.run([sys.executable,str(scripts/'review20.py'),str(run)],check=True,env=env)
    if t==20 and m in ('home','probe'):
        subprocess.run([sys.executable,str(scripts/compose),str(run),m],check=True,env=env)
    elif m=='home':
        subprocess.run([sys.executable,str(scripts/'compose_home.py'),str(run)],check=True,env=env)
        print('Return',run/'return.mp4')
    print('Done',run)
def configure_study_controller():
    """Keep the host's binary-compatible Debian NumPy/SciPy pair in the controller only."""
    dist=Path("/usr/lib/python3/dist-packages")
    extra=ROOT.parent/"robodojo-replay/.deps"
    if (Path(sys.executable).resolve().parent==Path("/usr/bin") and (dist/"scipy").is_dir()
            and (dist/"numpy").is_dir() and (extra/"pxr").is_dir()):
        for folder in [extra,dist]:
            sys.path.insert(1,str(folder))
        os.environ["PYTHONPATH"]=os.pathsep.join(dict.fromkeys(
            [str(dist),str(extra)]+[v for v in os.environ.get("PYTHONPATH","").split(os.pathsep) if v]))
        os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
        os.environ.setdefault("OMP_NUM_THREADS","1")


if __name__=='__main__':
    if sys.argv[1:2]==["study"] or (not sys.argv[1:2] or sys.argv[1] not in ("experiment","regression","priors","verify-run")):
        configure_study_controller()
    if sys.argv[1:2] == ["study"]:
        from v16.admission.entry import dispatch as study
        raise SystemExit(study(sys.argv[2:]))
    if sys.argv[1:2] == ["verify-run"]:
        from experiments.postflight import main as verify
        raise SystemExit(verify(sys.argv[2:]))
    if sys.argv[1:2] == ["priors"]:
        from experiments.priors import main as priors
        raise SystemExit(priors(sys.argv[2:]))
    if sys.argv[1:2] == ["regression"]:
        from experiments.regression import main as regression
        raise SystemExit(regression(sys.argv[2:]))
    if sys.argv[1:2] == ['experiment']:
        os.execv(sys.executable, [sys.executable, str(ROOT/'experiment.py'), *sys.argv[2:]])
    main()
