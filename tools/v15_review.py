"""Read-only paired calibration reports for the common repair operators."""
from pathlib import Path
from collections import Counter
import argparse
import json
from html import escape
from experiments.io import load,sha,digest

def check(ok,why):
    if not ok:raise ValueError(why)

def count(section):
    return dict(Counter(r['status'] for r in section['rows']))

def extract(path):
    root=Path(path)
    summary=load(root/'summary.json')
    frozen=load(root/'freeze.json')
    protocol=load(root/'protocol.json')
    check(summary['freeze']==sha(root/'freeze.json') and summary['selected']==frozen['selected'] and
        frozen['protocol']==sha(root/'protocol.json'),'Changed freeze')
    check(frozen['calibration']==digest(summary['rows']) and frozen['decisions']==digest(summary['decisions'])
          and frozen['calls']==summary['calls'] and summary['version']==protocol['version']
          and summary['task']==protocol['task'] and summary['mode']==protocol['mode']=='repair',
          'Unverified calibration or decision ledger')
    check(len({r['command_sha256'] for r in summary['rows']})==1,'Changed measured command sequence')
    decisions={i:d for d in summary['decisions'] for i in d['candidate']}
    ids={i for values in summary['selected'].values() for i in values}
    attempts=[]
    for r in summary['rows']:
        if r['split']!='calibration':continue
        folder=root/'reviews'/r['id']
        for name,key in r['proofs'].items():
            check(sha(folder/name)==key,'Changed review')
        v=load(folder/'verdict.json')
        check(v==r['verdict'] and v['strict_verified'],'Invalid robot proof')
        q=load(folder/'quality.json')['gates']
        items=[]
        for a in q['collision']['rows']:
            m=a['metrics']
            items.append(dict(name=a['object'],status=a['status'],reason=a['reason'],
                hull=m.get('cooked_max_mm'),pad=m.get('max_ray_error_mm'),
                p95=[x['p95_mm'] for x in m.get('geometry',{}).get('surface_error',{}).values()]))
        events=[dict(stage=z['stage'],obj=z['object'],start=z['start'],end=z['end'],status=z['status'],reason=z['reason'])
                for z in q['interaction']['rows']]
        reset=[]
        for first,last in zip(q['initial']['rows'],q['settled']['rows'],strict=True):
            check(first['object']==last['object'],'Reordered root')
            reset.append(dict(name=first['object'],initial=first['status'],settled=last['status'],
                              overhead=first['metrics'].get('overhead_xy_mm'),wrist=first['metrics'].get('wrist_px'),
                              reason=last['reason'] if last['status']!='pass' else first['reason']))
        track=[]
        for obs in q['tracking']['rows']:
            m=obs['metrics']
            track.append(dict(obj=obs['object'],stage=obs['stage'],role=obs['role'],status=obs['status'],
                          start=obs['start'],end=obs['end'],reason=obs['reason'],excursion=m.get('max_excursion_mm'),
                          rise=m.get('max_origin_rise_mm'),turn=m.get('max_rotation_deg')))
        probe=load(folder/'probe.json')
        checks=[]
        for comparison in [probe['same_clock'],*probe['convergence']]:
            for label,metrics in comparison['objects'].items():
                checks.append(dict(name=label,hz=comparison['hz'],repeat=comparison is probe['same_clock'],
                    status=metrics['status'],peak_mm=metrics.get('position_peak_mm'),
                    peak_deg=metrics.get('angle_peak_deg'),p95_mm=metrics.get('position_p95_mm')))
        proof=root/'feedback'/(r['id']+'-consistency.json')
        iso=None
        if summary['version'].startswith('EvidenceReplay-15.') and r['operator']!='baseline':
            check(proof.is_file(),'Missing isolated witness')
        if proof.is_file():
            iso=load(proof)
            trial=root/'runs'/r['run']
            check(iso['actual']==sha(trial/'states.npz') and iso['exact'],'Isolated screen mismatch')
            files=[p for p in (root/'receipts').glob('*isolated-*.json') if sha(p)==iso['receipt']]
            check(len(files)==1,'Unbound isolation witness')
            raw=load(files[0])
            check(iso['screen']==sha(root/'screen'/files[0].stem/'screen.npz')==raw['response']['traces']['screen.npz'],
                  'Isolated states changed')
            from v15.runner import verify_replay
            measured=verify_replay(root/'screen'/files[0].stem,trial,summary['task'])
            check(iso==dict(measured,receipt=sha(files[0])),'Incorrect isolation claim')
        decision=root/'decisions'/(r['id']+'.json')
        check((r['id'] in decisions)==decision.exists() and
              (not decision.exists() or decisions[r['id']]==load(decision)),'Changed trial decision')
        attempts.append(dict(id=r['id'],episode=r['episode'],operator=r['operator'],crf=v['score'],accepted=v['accepted'],
            selected=r['id'] in ids,proof=iso,events=events,solver=checks,reset=reset,track=track,items=items,numerical=v['inspection']['numerical'],
            sections={k:count(s) for k,s in q.items()},failed=v['failed'],
            regressions=load(decision)['regressions'] if decision.exists() else []))
    if len({r['episode'] for r in attempts})!=1 or sum(a['selected'] for a in attempts)!=1:
        raise ValueError('Use one development recording per report')
    guards=[]
    for f in sorted((root/'proposals').glob('*-registration.json')):
        report=load(f)
        rows=report['candidates']
        valid=[i for i in rows if i['admitted']]
        check(report['total']==len(rows) and report['kept']==len(valid)
              and all(x['admitted']==(not x['rejected']) for x in rows),'Invalid registration ledger')
        if valid:
            from v15.guarded.registration import token
            name=f.name.removesuffix('-registration.json')
            inputs=load(root/'screen'/name/'inputs.json')
            checks=[token(dict(environment=e,scale=k)) for e,k in zip(inputs['candidates'],inputs['scale'],strict=True)]
            check([r['projected'] for r in valid]==checks,'Different admitted proposals')
        guards.append(dict(bank=f.stem.split('-')[-2],total=len(rows),kept=len(valid),
                           conflict=sum(bool(x['original_losses']) for x in rows),
                           repaired=sum(bool(x['original_losses']) for x in valid),
                           reasons=dict(Counter(s for x in rows for s in x['rejected']))))
    isolation=[]
    for f in (root/'models').glob('*/registration.json'):
        record=load(f)
        for trial in record['trials']:
            failures=[f"{k} / {v}" for k,z in trial['blocked'].items() for v in z]
            check(trial['eligible']==(not failures),'Changed isolated decision')
            isolation.append(dict(name=trial['folder'],eligible=trial['eligible'],failures=failures))
        check(record['kept']==sum(z['eligible'] for z in record['trials']),'Invalid isolated count')
    retry=[]
    for f in (root/'models').glob('*/recovery.json'):
        record=load(f)
        rejected={t['name'] for t in isolation if not t['eligible']}
        check(len(rejected)==len(isolation) and rejected,'Retry outside registered scope')
        for t in record['attempts']:
            check(t['parent'] in rejected,'Unknown retry parent')
            if 'folder' in t:
                receipt=root/'receipts'/(t['folder']+'.json')
                check(t['receipt']==sha(receipt),'Unverified recovery trial')
                for name,h in load(receipt)['response']['traces'].items():
                    check(sha(root/'screen'/t['folder']/name)==h,'Changed recovery state')
                check(t['eligible']==(not t['blocked']),'Changed recovery eligibility')
            retry.append(dict(parent=t['parent'],edits=t['edits'],eligible=t['eligible'],
                              reason=t.get('reason') or ', '.join(t.get('blocked',[])) or 'Retained for full evaluation'))
        check(record['kept']==sum(z['eligible'] for z in record['attempts']),'Invalid recovery count')
    return dict(task=summary['task'],episode=attempts[0]['episode'],attempts=attempts,version=summary['version'],
        guard=guards,isolation=isolation,retry=retry,command=summary['rows'][0]['command_sha256'],budget=protocol['budget'],freeze=summary['freeze'],owners=len(protocol['roles']),backend=protocol['backend'],calls=len(summary['calls']))

def selected(record):
    return next(a for a in record['attempts'] if a['selected'])

def frac(a,field):
    values=a['sections'][field]
    return f"{values.get('pass',0)} / {sum(values.values())}"

def show(row):
    v=row['status']
    return f'<span class="{v}">{v.upper()}</span>'

def table(fields,rows):
    return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+escape(k)+'</th>' for k in fields)+'</tr></thead><tbody>'+''.join(
        '<tr>'+''.join('<td>'+v+'</td>' for v in row)+'</tr>' for row in rows)+'</tbody></table></div>'

def card(before,after):
    x,y=selected(before),selected(after)
    check((before['task'],before['episode'])==(after['task'],after['episode']),'Different episode')
    check(before['command']==after['command'],'Different measured robot input')
    check([(e['stage'],e['obj'],e['start'],e['end']) for e in x['events']]==[(e['stage'],e['obj'],e['start'],e['end']) for e in y['events']],
          'Event definitions changed')
    check([e['name'] for e in x['items']]==[e['name'] for e in y['items']],'Object names changed')
    heading=f"Task {after['task']:02d} · Episode {after['episode']}"
    verdict='Accepted' if y['accepted'] else 'Provisional'
    brief=[(escape(k),escape(a),escape(b)) for k,a,b in [
        ('Collision inventory',frac(x,'collision'),frac(y,'collision')),
        ('Initial landmarks',frac(x,'initial'),frac(y,'initial')),
        ('Landmarks after settling',frac(x,'settled'),frac(y,'settled')),
        ('Interaction events',frac(x,'interaction'),frac(y,'interaction')),
        ('Observed object windows',frac(x,'tracking'),frac(y,'tracking')),
        ('Unresolved windows',str(x['sections']['tracking'].get('unknown',0)),str(y['sections']['tracking'].get('unknown',0))),
        ('Numerical checks',x['numerical'],y['numerical']),
        ('Intervention budget',str(before['budget']),str(after['budget'])),('CRF',f"{x['crf']:.4f}",f"{y['crf']:.4f}")]]
    def number(v):return '—' if v is None else f'{v:.2f}'
    checks=[]
    for a,b in zip(x['reset'],y['reset'],strict=True):
        check(a['name']==b['name'],'Reset identities changed')
        checks.append((escape(b['name']),show(dict(status=b['initial'])),show(dict(status=b['settled'])),
                       number(b['overhead']),number(b['wrist']),escape(b['reason'])))
    tracking=[]
    for a,b in zip(x['track'],y['track'],strict=True):
        check(all(a[k]==b[k] for k in ('obj','stage','start','end')),'Different observation windows')
        tracking.append((escape(b['obj']),escape(b['stage']),escape(b['role']),show(a),show(b),
                         number(b['excursion']),number(b['rise']),number(b['turn']),escape(b['reason'])))
    guards=''
    if after['guard'] or after['isolation']:
        guards='<details><summary>Candidate screening</summary>'
        if after['guard']:
            data=[]
            for b in after['guard']:
                reasons=', '.join(f'{k} × {v}' for k,v in b['reasons'].items())
                data.append((escape(b['bank']),str(b['total']),str(b['conflict']),str(b['repaired']),str(b['kept']),escape(reasons or '—')))
            guards+='<p class="small">A conflict would invalidate an earlier landmark. Recovered candidates preserve these landmarks after projection. They still need a full physics trial.</p>'
            guards+=table(['Bank','Tried','Conflicts','Recovered','Admitted','Excluded by'],data)
        if after['isolation']:
            data=[(escape(b['name']),'Eligible' if b['eligible'] else 'Blocked',escape(', '.join(b['failures']) or '—')) for b in after['isolation']]
            guards+=table(['Isolated candidate','Reset check','Lost evidence'],data)
        if after['retry']:
            data=[]
            for t in after['retry']:
                edits=', '.join(f"{e['object']} ({e['shift_mm'][0]:+.2f}, {e['shift_mm'][1]:+.2f})" for e in t['edits'])
                data.append((escape(t['parent']),escape(edits),'Eligible' if t['eligible'] else 'Blocked',escape(t['reason'])))
            guards+='<p class="small">A fresh simulation measures each correction. Only initial XY changes. A retry still faces every full-trial check.</p>'
            guards+=table(['Retry of','Initial XY shift in mm','Reset check','Evidence'],data)
        guards+='</details>'
    inventory=[]
    for a,b in zip(x['items'],y['items'],strict=True):
        metric=(f"Peak ray error {b['pad']:.3f} mm" if b['pad'] is not None else
                'Surface p95 '+', '.join(f"{v:.2f}" for v in b['p95'])+' mm' if b['p95'] else b['reason'])
        inventory.append((escape(a['name']),show(a),show(b),escape(metric)))
    events=[]
    for a,b in zip(x['events'],y['events'],strict=True):
        events.append((escape(a['stage']),escape(a['obj']),str(a['start'])+'–'+str(a['end']),show(a),show(b),escape(b['reason'])))
    trials=[]
    physics=[]
    for b in after['attempts']:
        for result in b['solver']:
            test=('Same rate' if result['repeat'] else 'Finer step')+f" · {result['hz']} Hz"
            physics.append((escape(b['id']),escape(result['name']),test,show(result),number(result['p95_mm']),
                            number(result['peak_mm']),number(result['peak_deg'])))
        state='Selected' if b['selected'] else ('Rolled back' if b['regressions'] else 'Retained in log')
        checkinfo=f"{b['proof']['frames']} exact frames" if b['proof'] else 'Initial solve'
        trials.append((escape(b['id']),state,frac(b,'interaction'),f"{b['crf']:.4f}",str(len(b['regressions'])),checkinfo))
    return (f'<article><div class="row"><h2>{heading}</h2><b>{verdict}</b></div>'+
        table(['Checks',before['version'],after['version']],brief)+
        guards+'<details><summary>Initial and settled layout</summary>'+table(['Object','Initial','Settled','XY mm','Wrist px','Current evidence'],checks)+'</details>'+
        '<details><summary>Collision surfaces</summary>'+table(['Object','Earlier','Current','Current readback'],inventory)+'</details>'+
        '<details><summary>All interaction windows</summary>'+table(['Stage','Target','Frames','Earlier','Current','Current observation'],events)+'</details>'+
        '<details><summary>Object motion across all stages</summary><p class="small">Current simulated peak values relative to the start of each window. A large excursion alone cannot prove a grasp.</p><div class="motion">'+table(['Object','Stage','Role','Earlier','Current','Travel mm','Rise mm','Turn °','Evidence'],tracking)+'</div></details>'+
        '<details><summary>Solver repeatability and step size</summary><p class="small">Each row compares two simulations of the same robot recording. Differences are measured against the original solver rate. These are numerical sensitivity checks, separate from camera errors.</p><div class="motion">'+table(['Trial','Object','Check','Status','p95 mm','Peak mm','Peak °'],physics)+'</div></details>'+
        '<details><summary>Selection and rollback</summary>'+table(['Trial','Decision','Events','CRF','Regressions','Isolation'],trials)+
        '<p class="small">Freeze SHA-256 &nbsp; '+after['freeze']+'</p></details></article>')

STYLE="""*{box-sizing:border-box}body{margin:0;background:#eef3f0;color:#183632;font:16px/1.5 system-ui}
main{max-width:1140px;margin:4% auto;padding:18px}h1{font-size:clamp(28px,5vw,54px);margin:.1em 0;line-height:1.1;letter-spacing:-.04em}
h2{font-size:clamp(21px,3vw,28px);letter-spacing:-.03em;margin:0}p{max-width:83ch}
article{border-radius:12px;padding:24px 28px;margin:28px 0;background:white;border:1px solid #d8e2db}
header{background:#153b36;color:white;border-radius:16px;padding:32px}
small{color:#a2ded1;letter-spacing:.10em;font-weight:600}.row{display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;margin-bottom:15px}
b{background:#fff3da;border-radius:5px;padding:5px 11px;color:#834209}details{border-top:1px solid #d8e2db}
summary{cursor:pointer;padding:14px 0;font-weight:620}.scroll{overflow:auto;margin:0 0 18px}table{border-collapse:collapse;width:100%}
th,td{text-align:left;padding:9px 10px;border-bottom:1px solid #e7edeb;font-size:14px;vertical-align:top}
.motion .scroll{max-height:440px}.motion th{position:sticky;top:0}th{background:#edf5f1;font-weight:650}td:first-child,th{white-space:nowrap}td:last-child{min-width:150px}
.pass,.fail,.unknown{font:650 12px system-ui}.pass{color:#007358}.fail{color:#a33020}.unknown{color:#995f14}
.small{color:#526c68;font-size:13px;overflow-wrap:anywhere}
@media(max-width:600px){main{padding:10px}article,header{padding:16px}td,th{padding:7px 6px}}"""

def save(pairs,out):
    out=Path(out)
    out.mkdir(parents=True,exist_ok=True)
    rows=[(extract(a),extract(b)) for a,b in pairs]
    cards=''.join(card(a,b) for a,b in rows)
    report='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Cross-task replay review</title><style>'''+STYLE+'''</style><body><main>
<header><small>REAL2SIM &nbsp; / &nbsp; CALIBRATION REGRESSIONS</small>
<h1>What changed across tasks?</h1>
<p>Each pair uses the same measured robot samples. Only selected scenes contribute to the summary. Expand the sections below for asset checks, event failures and candidate decisions.</p></header>
<p>CRF measures replay evidence on a 0–1 scale. An accepted scene must also pass every independent gate. Each fraction counts passed checks over all required checks. Unknown observations remain unresolved.</p>'''+cards+'''
<p class="small">The original studies can have different intervention budgets. These are descriptive development regressions. No holdout or real-robot transfer claim. Isolated pose equality checks reproducibility at the recorded frames. The numerical gate also tests finer integration and physical fixtures.</p></main></body></html>'''
    (out/'index.html').write_text(report)
    (out/'review.json').write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n')
    return rows

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pair',nargs=2,type=Path,action='append',required=True,metavar=('EARLIER','CURRENT'))
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    save(args.pair,args.out)
