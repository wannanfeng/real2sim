"""Independent public-input construction and command replay pilot."""
import argparse
from contextlib import contextmanager
from ar2s import study
from ar2s.study import amend
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from ar2s.source import PKG,load,write,sha


def wait(path,proc,timeout):
    end=time.monotonic()+timeout
    while not path.is_file():
        if (proc and proc.poll() is not None) or time.monotonic()>=end:
            raise RuntimeError('No Isaac response. Inspect '+str(path.parent/'worker.log'))
        time.sleep(.3)


@contextmanager
def isaac(root,gpu,existing=None):
    queue=existing or root/'worker'
    worker=None
    if existing is None:
        queue.mkdir()
        cmd=[os.environ.get('ISAAC_PYTHON',sys.executable),'-Bu','-m','ar2s.worker',str(queue),str(gpu)]
        env=os.environ.copy()
        env.pop('PYTHONPATH',None)
        with (queue/'worker.log').open('xb') as log:
            worker=subprocess.Popen(cmd,env=env,cwd=PKG.parent,stdout=log,stderr=subprocess.STDOUT)
    try:
        wait(queue/'ready.json',worker,600)
        if load(queue/'ready.json')['gpu']!=gpu or (queue/'stop').exists():
            raise RuntimeError('Stopped or mismatched solver')
        def solve(request):
            n=len(list(queue.glob('request-*.json')))
            if len(list(queue.glob('result-*.json')))!=n:
                raise RuntimeError('Busy solver')
            tmp=queue/'pending.json'
            write(tmp,request)
            tmp.rename(queue/f'request-{n}.json')
            path=queue/f'result-{n}.json'
            wait(path,worker,1200)
            response=load(path)
            if 'error' in response:
                raise RuntimeError(response['error'])
            return response
        yield solve
    finally:
        if worker:
            (queue/'stop').touch()
            try:
                worker.wait(timeout=60)
            except subprocess.TimeoutExpired:
                worker.terminate()
                worker.wait(timeout=20)


def propose(root,context,trial,thread,model):
    from ar2s.session import ask
    home=root/'evidence'
    runs=root/'trials'
    prompt=(PKG.parent/"skill/SKILL.md").read_text()+"\n"+"""Calibrate one static physical scene. Only public data and original analytic primitives are available.
Use run and view_image to inspect frame-zero RGB, observed.npz (action, q, v, effort, t),
known acquisition geometry, analytic parameters, achieved control states, contacts and earlier results.
Read verdict.json and check the first failed event against earlier successful stages and all affected objects.
Inspect the provided time-aligned review video and event images if present. Check both moving supports and the hands.
The data folder has analogues.json with sources. Use these as weak priors. Propose only changes
supported by visible geometry or contact evidence. Consider shape, positioning, release and support.
Never modify the station, controls, goals, clocks or evaluation. No state resets or pose trajectories.
Choose base as the ID of a previously evaluated trial. Give a prediction that can be checked.
Return only JSON such as {"base":"000","changes":{"left_button":{"mass":0.15}},"evidence":"...","prediction":"..."}
or {"finish":"...","limitations":"..."}. Pose units are [x_m,y_m,yaw_deg,clearance_m].
Keep unobserved quantities uncertain. An improved tracking error cannot certify the task.
All paths and the latest result follow.\n"""
    facts=dict(evidence=str(home),studies=str(runs),current=trial,results=context)
    images=sorted(home.glob('*.png'))+sorted((runs/trial).glob('compare-event-*.jpg'))[:2]
    reply,meta=ask(root/'scratch',prompt+json.dumps(facts),thread,model=model,images=images,
                   read_roots=[home,runs],timeout=600)
    write(root/f'proposal-{trial}.json',dict(reply=reply,tool_counts=meta['successful_tools']))
    return reply,meta['thread']


def present(root,summary):
    key=summary['selected']
    trial=summary['trials'][key]
    print(json.dumps(dict(path=str(root),selected=key,**{k:trial[k] for k in (
        'accepted','task_success','score','passed','attempts','failed','reference')})),flush=True)
    return trial['accepted']


def movie(root,key,dataset,dest=None):
    from ar2s.media import compare
    run=root/'trials'/key
    compare(dataset,root/'evidence',run,dest or run/'compare.mp4')


def execute(a,root,base,cfg,solve,budget):
    thread=None
    configs={}
    stats={}
    status='frozen'
    for index in range(budget+1):
        key=f'{index:03d}'
        out=root/'trials'/key
        if base['code']!=study.pins(base['task']):
            raise ValueError('Model or evaluator changed after launch')
        payload={k:base[k] for k in ('metadata','signals','clicks','profile','mode','servo','identification')}
        reply=solve(dict(**payload,evidence=str(root/'evidence'),configuration=cfg,out=str(out)))
        write(out/'receipt.json',reply)
        configs[key]=cfg
        stats[key]=study.measure(root/'evidence',out,base,cfg)
        entry=stats[key]
        print('TRIAL',key,'accepted',entry['accepted'],'CRF',round(entry['score'],4),entry['failed'],flush=True)
        if index==budget:
            break
        if entry['accepted'] and not a.refine:
            status='accepted'
            break
        if not a.no_review:
            movie(root,key,a.dataset)
        try:
            correction,thread=propose(root,stats,key,thread,a.model)
            if correction.get('finish'):
                status='owner_finished'
                break
            if not correction.get('evidence') or not correction.get('prediction'):
                raise ValueError('Missing measurement or prediction')
            cfg=amend(configs[correction['base']],correction['changes'])
            status='budget_consumed'
        except Exception as err:
            # Leave a fully auditable solved trial if the agent or a tool is unavailable.
            status='proposal_failed'
            study.finish(root,base,stats,status)
            raise RuntimeError('Proposal failed. Completed trials remain available for audit.') from err
    summary=study.finish(root,base,stats,status)
    if a.movie and not (root/'trials'/summary['selected']/'compare.mp4').exists():
        movie(root,summary['selected'],a.dataset)
    present(root,summary)
    return summary,configs[summary['selected']]


def launch(a):
    root=a.out.resolve()
    if a.audit:
        summary=study.review(root,a.dataset)
        ok=present(root,summary)
        if a.movie:
            movie(root,summary['selected'],a.dataset,a.movie_path)
        ledger=root/'transfer.json'
        if ledger.is_file():
            base=load(root/'inputs.json')
            freeze=load(root/'freeze.json')
            selected=load(root/'trials'/summary['selected']/'construction.json')['configuration']
            if study.freeze(base,selected)!=freeze:
                raise ValueError('Frozen recipe changed')
            for ep,expected in load(ledger).items():
                sub=root/'transfer'/ep
                r=study.review(sub,a.dataset)
                scene=load(sub/'trials/000/construction.json')['configuration']
                if (len(r['trials'])!=1 or r['episode']!=int(ep) or sha(sub/'summary.json')!=expected
                        or study.freeze(load(sub/'inputs.json'),scene)!=freeze):
                    raise ValueError('Invalid transfer ledger')
                ok=present(sub,r) and ok
        return ok
    task=a.task
    changes=load(a.edits) if a.edits else None
    if a.recipe:
        name=f'{task:02d}-'+('shared' if task==17 else str(a.episode))+'.json'
        file=PKG.parent/'recipes'/name
        alternative=file.with_name('loaded-'+name)
        changes=load(alternative if a.profile=='loaded' and alternative.is_file() else file)
    ident=load(a.identification or PKG/'identified.json') if a.profile in ('identified','loaded') else None
    base,cfg=study.setup(root,a.dataset,task,a.episode,a.profile,ident,a.servo,
                         load(a.clicks) if a.clicks else None,changes)
    if a.preflight:
        print('Verified input and stationary construction parameters',root/'inputs.json')
        return True
    with isaac(root,a.gpu,a.worker) as solve:
        summary,selected=execute(a,root,base,cfg,solve,a.budget)
        ok=summary['trials'][summary['selected']]['accepted']
        if a.test_episodes:
            frozen=study.freeze(base,selected)
            write(root/'freeze.json',frozen)
            ledger={}
            for ep in a.test_episodes:
                sub=root/'transfer'/str(ep)
                spec,trial=study.setup(sub,a.dataset,task,ep,a.profile,ident,a.servo,template=frozen)
                result,_=execute(a,sub,spec,trial,solve,0)
                ok=result['trials']['000']['accepted'] and ok
                ledger[str(ep)]=sha(sub/'summary.json')
            write(root/'transfer.json',ledger)
    return ok


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--dataset',type=Path,help='Pinned public LeRobot root. Optional in offline audit mode.')
    p.add_argument('--audit',action='store_true',help='Recompute without running Isaac. Include --dataset to verify public source rows again.')
    p.add_argument('--task',type=int,choices=(5,17,39))
    p.add_argument('--episode',type=int)
    p.add_argument('--test-episodes',type=int,nargs='+',help='Freeze physics then place switches from RGB frame zero')
    p.add_argument('--profile',choices=('vendor','unity','identified','loaded'),default='identified')
    p.add_argument('--servo',choices=('bounded','reference'),default='bounded')
    p.add_argument('--preflight',action='store_true')
    p.add_argument('--identification',type=Path,help='Alternative frozen station file from ar2s.calibrate')
    p.add_argument('--gpu',type=int,default=0)
    p.add_argument('--worker',type=Path,help='Same-release idle public worker')
    p.add_argument('--budget',type=int,default=0,help='Optional calibration proposals from a persistent Codex session')
    p.add_argument('--refine',action='store_true',help='Let the calibration owner continue after acceptance')
    p.add_argument('--model')
    p.add_argument('--no-review',action='store_true',help='Skip automatic comparison rendering during calibration')
    p.add_argument('--clicks',type=Path,help='Independent frame-zero annotations')
    p.add_argument('--movie',action='store_true',help='Render synchronized RGB and simulated observations')
    p.add_argument('--movie-path',type=Path,help='Destination for an audit rendering')
    p.add_argument('--strict',action='store_true',help='Exit 2 if any selected trial fails acceptance')
    group=p.add_mutually_exclusive_group()
    group.add_argument('--edits',type=Path,help='Static object fields for an explicit experiment')
    group.add_argument('--recipe',action='store_true',help='Use the supplied calibrated public recipe')
    args=p.parse_args()
    if not args.audit and (not args.dataset or not args.task or args.episode is None):
        p.error('Simulation requires --task --episode --dataset')
    if args.budget<0 or args.profile not in ('identified','loaded') and args.identification:
        p.error('Invalid budget or incompatible profile')
    if args.movie and args.dataset is None or args.movie_path and not (args.movie and args.audit):
        p.error('Rendering requires --dataset. --movie-path applies to --audit --movie.')
    if args.test_episodes and (args.task!=17 or args.clicks or args.episode in args.test_episodes or
                               len(set(args.test_episodes))!=len(args.test_episodes)):
        p.error('Transfer requires separate recordings of the registered switch layout')
    ok=launch(args)
    if args.strict and not ok:
        sys.exit(2)
