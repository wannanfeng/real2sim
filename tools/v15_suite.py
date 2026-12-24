"""Run or compare a suite of single-owner, calibration-only experiments.

Episode IDs are read from verified source studies. Never transfer fitted scene
values. The replay controller starts from the registered nominal environment.
"""
import argparse,csv,json,subprocess,sys
from pathlib import Path
from experiments.io import ROOT,load,sha
from tools import v15_review as review
from v15.guarded.registration import losses

def subjects(paths):
    by_id={}
    for source in paths:
        path=Path(source).resolve()
        protocol=load(path/'protocol.json')
        if (protocol['mode']!='repair' or len(protocol['calibration'])!=1
                or len(protocol['roles'])!=1 or any(protocol['panels'].values())):
            raise ValueError('Expected one single-owner calibration recording without tests')
        item=review.extract(path)
        key=item['task'],item['episode']
        if key in by_id:raise ValueError('Repeated recording')
        by_id[key]=(path,item)
    return by_id

def commands(old,root,gpu,override,usd):
    if gpu<0 or override is not None and not 0<=override<=24:raise ValueError('Invalid compute budget')
    for (task,episode),(path,item) in old.items():
        n=item['budget'] if override is None else override
        out=root/f'task{task:02d}-ep{episode}'
        args=[sys.executable,'-Bu',str(ROOT/'pipeline.py'),'study','repair','--backend','python',
              '--task',str(task),'--episode',str(episode),'--nominal','--budget',str(n),
              '--gpu',str(gpu),'--out',str(out)]
        if usd:args+=['--usd']
        yield out,args

def trial_checks(path,item):
    """Replay the same static veto on historical and new logged interventions."""
    base=next(r for r in item['attempts'] if r['operator']=='baseline')
    phases=('initial','settled')
    def witnesses(record):
        d=path/'reviews'/record['id']
        q=load(d/'quality.json')['gates']
        return {k:q[k]['rows'] for k in phases}
    old=witnesses(base)
    rows=[]
    for trial in item['attempts']:
        if trial['id']==base['id']:continue
        new=witnesses(trial)
        errors={k:losses(old[k],new[k]) for k in phases}
        rows.append(dict(task=item['task'],episode=item['episode'],trial=trial['id'],
            version=item['version'],selected=trial['selected'],accepted=trial['accepted'],
            crf=trial['crf'],reset_regression=any(errors.values()),
            initial=' | '.join(errors['initial']),settled=' | '.join(errors['settled']),
            rollback_checks=len(trial['regressions']),freeze=item['freeze']))
    return rows

def report(old,current,out):
    if old.keys()!=current.keys():raise ValueError('Different calibration recordings')
    cards=[]
    checks=[]
    verdicts=[]
    for key in old:
        first,a=old[key]
        last,b=current[key]
        review.card(a,b)
        for path,item in [(first,a),(last,b)]:checks.extend(trial_checks(path,item))
        x,y=review.selected(a),review.selected(b)
        verdicts.append(dict(task=key[0],episode=key[1],matched_budget=a['budget']==b['budget'],
            command=b['command'],version=b['version'],earlier_version=a['version'],retained=y['id'],
            old_crf=x['crf'],new_crf=y['crf'],accepted=y['accepted'],solver=y['numerical'],
            old_passed=x['sections']['interaction'].get('pass',0),new_passed=y['sections']['interaction'].get('pass',0),
            earlier_freeze=a['freeze'],current_freeze=b['freeze']))
        cards.append((first,last))
    out.mkdir(exist_ok=True,parents=True)
    review.save(cards,out)
    with (out/'reset-controls.csv').open('w',newline='') as f:
        if checks:
            w=csv.DictWriter(f,fieldnames=checks[0].keys())
            w.writeheader()
            w.writerows(checks)
    data=dict(coverage='Development calibration recordings only. Numeric scores and admission decisions are separate.',
              tasks=len({k[0] for k in old}),recordings=len(old),
              accepted=sum(d['accepted'] for d in verdicts),pairs=verdicts,interventions=checks)
    (out/'suite.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    return data

def run():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline',nargs='+',required=True,type=Path)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--current',nargs='+',type=Path)
    mode.add_argument('--run',action='store_true')
    mode.add_argument('--plan',action='store_true')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--gpu',type=int,default=1)
    p.add_argument('--budget',type=int)
    p.add_argument('--usd',action='store_true')
    p.add_argument('--require-pass',action='store_true')
    a=p.parse_args()
    root=a.out.resolve()
    old=subjects(a.baseline)
    if a.current:
        if a.budget is not None or a.usd:p.error('Select compute options only on a new run')
        current=subjects(a.current)
    else:
        jobs=list(commands(old,root,a.gpu,a.budget,a.usd))
        if a.plan:
            print(json.dumps([job for _,job in jobs],indent=2))
            return 0
        root.mkdir(parents=True,exist_ok=False)
        for out,job in jobs:
            subprocess.run(job,check=True,cwd=ROOT)
            digest=sha(out/'freeze.json')
            subprocess.run([sys.executable,'-Bu',str(ROOT/'pipeline.py'),'study','audit','--deep',
                            '--out',str(out),'--expect',digest],check=True,cwd=ROOT)
        current=subjects([out for out,_ in jobs])
    target=root/'comparison' if a.run else root
    target.mkdir(parents=True,exist_ok=False)
    data=report(old,current,target)
    print('Recorded',data['recordings'],'Accepted',data['accepted'],target/'index.html')
    return 2 if a.require_pass and data['accepted']!=data['recordings'] else 0

if __name__=='__main__':raise SystemExit(run())
