#!/usr/bin/env python3
"""Join frame-indexed simulation metrics and sparse evidence into a stage x object ledger.
Usage: python audit_objects.py states.csv evidence.json audit.csv
No interpolation, object pose inference or changes to the environment.
"""
import csv, json, math, sys, argparse
from pathlib import Path

def audit(states, spec):
    table = {}
    for row in states:
        key = (int(row['frame']), row['object'])
        if key in table: raise ValueError(f'duplicate frame, object {key}')
        table[key] = row
    objects = spec['objects']
    if len(objects) != len(set(objects)): raise ValueError('object ids must be unique')
    stages = spec['stages']
    if len(stages) != len({x['id'] for x in stages}): raise ValueError('repeated stage')
    checks = spec['checks']
    for c in checks:
        if c['object'] not in objects or not c.get('source') or c['begin']>c['end']:
            raise ValueError(f'invalid check {c}')
        if c.get('scope','anchor') not in ('anchor','invariant') or c['lower']>c['upper']:
            raise ValueError(f'invalid scope or interval {c}')
        if c.get('scope')=='invariant':
            covered=all(any(s['begin']<=f<=s['end'] for s in stages) for f in range(c['begin'],c['end']+1))
        else:covered=any(s['begin']<=c['begin'] and s['end']>=c['end'] for s in stages)
        if not covered:
            raise ValueError(f'check must be covered by a stage {c}')
    out = []
    for s in stages:
        a,b = s['begin'],s['end']
        if a>b: raise ValueError('reversed stage')
        for name in objects:
            frames = [table.get((n,name)) for n in range(a,b+1)]
            if any(f is None for f in frames): raise ValueError(f'missing states for {s["id"]} {name}')
            verdicts = []
            fails = []
            for c in checks:
                left,right = max(a,c['begin']),min(b,c['end'])
                if c['object']!=name or left>right: continue
                field=c['metric']
                if c.get('scope','anchor')=='invariant': scope='invariant'
                else: scope='anchor'
                if scope=='anchor' and not (a<=c['begin'] and c['end']<=b): continue
                tested=[]
                for n in range(left,right+1):
                    value = table[n,name].get(field)
                    if value in (None,''): raise ValueError(f'missing metric {field} frame {n}, {name}')
                    num=float(value)
                    if not math.isfinite(num):raise ValueError(f'nonfinite {name}, {n}, {field}')
                    tested.append(num)
                bad=[left+k for k,v in enumerate(tested) if not c['lower']<=v<=c['upper']]
                fails.extend(bad)
                verdicts.append(dict(metric=field,scope=scope,source=c['source'],window=[left,right],
                  expected=[c['lower'],c['upper']],observed=[min(tested),max(tested)],
                  first_mismatch=bad[0] if bad else None,bad_samples=len(bad)))
            row=dict(stage=s['id'],object=name,begin=a,end=b,role=s.get('roles',{}).get(name,'context'),
                     verdict='mismatch' if fails else 'checked' if verdicts else 'unknown',
                     first_mismatch=min(fails) if fails else '',checks=len(verdicts),
                     details=json.dumps(verdicts,ensure_ascii=False,separators=(',',':')))
            for field in spec.get('summarize',[]):
                values=[float(r[field])for r in frames]
                if not all(math.isfinite(v) for v in values):raise ValueError(field)
                for key,val in zip(('entry','exit','min','max'),[values[0],values[-1],min(values),max(values)]):
                    row[field+'_'+key]=round(val,4)
            out.append(row)
    return out

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('states',type=Path);p.add_argument('evidence',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--fail-on-mismatch',action='store_true')
    args=p.parse_args()
    spec=json.loads(args.evidence.read_text(encoding='utf-8'))
    with args.states.open(encoding='utf-8-sig',newline='')as f:rows=audit(csv.DictReader(f),spec)
    with args.out.open('w',encoding='utf-8-sig',newline='')as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    counts={k:sum(r['verdict']==k for r in rows) for k in ['mismatch','checked','unknown']}
    print(json.dumps(counts))
    return int(args.fail_on_mismatch and counts['mismatch']>0)
if __name__=='__main__':sys.exit(main())
