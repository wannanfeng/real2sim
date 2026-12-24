"""Paired CRF-v1/v2 sensitivity report on identical traces. This does not change the score."""
from pathlib import Path
from argparse import ArgumentParser
from math import isclose
from statistics import fmean, pstdev
from experiments.io import load
import csv
import json


def row(owner,episode,v):
    return dict(owner=owner,episode=episode,v1=v['legacy_score'],v2=v['score'],
                valid=v['status']!='invalid',legacy_pass=v['legacy_physical_pass'],accepted=v['accepted'],
                failed=' | '.join(v['failed']+v['missing']+v['invalid']))


def old(root,eps):
    from v9 import press, metric
    for k in (1,2,3):
        for e in eps:
            out=root/'runs'/f'test-k{k}-ep{e}'
            cfg=load(out/'config.json')
            model={k:cfg['params'][k] for k in press.FIELDS}
            rec=press.measure(e,out,model)
            v=metric.evaluate(rec,press.case(e))
            if not isclose(v['legacy_score'],load(out/'score.json')['score'],abs_tol=1e-8):
                raise ValueError('Legacy score did not reproduce')
            yield row('k'+str(k),e,v)


def summary(rows):
    # Within-episode ranges separate candidate sensitivity from dataset difficulty.
    result={}
    eps=sorted({r['episode'] for r in rows})
    for m in ('v1','v2'):
        def span(xs):
            return max(xs)-min(xs)
        vals=[r[m] for r in rows]
        by_ep={str(e):span([r[m] for r in rows if r['episode']==e]) for e in eps}
        result[m]=dict(mean=fmean(vals),sd=pstdev(vals),minimum=min(vals),maximum=max(vals),range=span(vals),
                       over_98=sum(x>=98 for x in vals),mean_within_episode_range=fmean(by_ep.values()),
                       within_episode_range=by_ep)
    return dict(n=len(rows),episodes=eps,**result)


def analyze(root,dest,baseline=False):
    from v9.evidence import TASKS
    eps=TASKS[17][3:]
    if baseline:
        rows=list(old(root,eps))
    else:
        data=load(root/'summary.json')
        rows=[row(r['owner'],r['episode'],r['verdict']) for r in data['rows']
              if r['split']=='test' and r['episode'] in eps]
    if len(rows)!=21 or len(set((x['owner'],x['episode']) for x in rows))!=21:
        raise ValueError('Expected three paired panels')
    result=dict(scope="Repeated Task 17 benchmark. All K on the same seven recordings. "
                      "Larger spread alone does not establish validity or superior transfer.",
                full=summary(rows),physically_accepted_v1=summary([r for r in rows if r['legacy_pass']]),
                by_owner={o:summary([r for r in rows if r['owner']==o]) for o in ('k1','k2','k3')},
                invalid=sum(not r['valid'] for r in rows))
    dest.mkdir(exist_ok=True,parents=True)
    with (dest/'paired.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (dest/'spread.json').write_text(json.dumps(result,indent=2)+'\n')
    print('PAIRED',dest, result['full'])
    return result


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('dest',type=Path)
    p.add_argument('--v8-traces',action='store_true')
    a=p.parse_args()
    analyze(a.root,a.dest,a.v8_traces)
