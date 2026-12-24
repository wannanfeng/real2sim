"""Turn observed failures into repair priorities shared by the registered adapters."""
from collections import Counter,defaultdict
from pathlib import Path
from experiments.io import load,digest,plain,sha
from v13 import graph

def classify(review,registry,verdict):
    gates=review["gates"]
    failures=[]
    def report(code,obj,when,reason,**extra):
        failures.append(dict(code=code,object=obj,stage=when,reason=reason,**extra))
    for key in ('inventory','initial','settled','collision'):
        for row in gates[key]['rows']:
            if row['status']=='pass':continue
            obj=row['object']
            if key=='inventory':code='source'
            elif key=='collision':
                code='finger_surface' if '_finger_' in obj else 'prop_surface'
            else:
                code='missing_landmark' if row['status']=='unknown' else 'support' if 'Table offset' in row['reason'] else 'registration'
            report(code,obj,'F0',row['reason'],gate=key,status=row['status'])
    # A valid travel pulse can still be part of a single merged contact.
    missing=set(verdict['failed'])
    ledger=defaultdict(list)
    for event in registry['events']:
        name,stage=event['object'],event['stage']
        ledger[name].append(stage)
        for phase in event['phases']:
            if phase['status']=='pass':continue
            code={'press':'reach','grasp':'acquisition','close':'acquisition','lift':'lift',
                'carry':'transport','settle':'rest','release':'release','withdraw':'withdrawal'}.get(phase['id'],'interaction')
            report(code,name,stage,event['reason'],phase=phase['id'],start=phase['start'],end=phase['end'],status=phase['status'])
        if 'contact/'+stage in missing and event['status']=='pass':
            report('contact_interval',name,stage,'Local event passed but the continuous contact sequence failed.',
                   predecessor=ledger[name][-2] if len(ledger[name])>1 else None)
    for row in gates['tracking']['rows']:
        if row['status']!='pass':
            report('reobserve' if row['status']=='unknown' else 'disturbance',row['object'],row['stage'],
                   row['reason'],start=row['start'],end=row['end'],status=row['status'])
    if verdict['inspection']['numerical']!='pass':report('convergence','station','reset','Check independent clock and convergence')
    return plain(dict(counts=dict(Counter(f['code'] for f in failures)),failures=failures,attempts=dict(ledger),
        evidence=digest([review,registry,verdict])))

def history(paths):
    """Read only the first training solve per recording. Never consult test results."""
    sources={}
    for path in map(Path,paths):
        summary=load(path/'summary.json')
        for rec in summary['rows']:
            if rec['split']!='calibration' or rec['operator']!='baseline':continue
            name=f"{summary['task']:02d}-{rec['episode']}"
            if name in sources:continue
            folder=path/'reviews'/rec['id']
            for file in ('quality.json','graph.json','verdict.json'):
                if sha(folder/file)!=rec['proofs'][file]:raise ValueError("Unbound case evidence")
            report=classify(load(folder/'quality.json'),load(folder/'graph.json'),load(folder/'verdict.json'))
            sources[name]=dict(evidence=report['evidence'],counts=report['counts'])
    common=Counter(k for r in sources.values() for k in r['counts'])
    return dict(scope='Calibration baselines only. No fitted pose, coefficient or test observation is transferred.',
                cases=sources,recurring={k:v for k,v in common.items() if v>=2})

def priority(item,feedback):
    """Rank only authorized operators. The independent promotion rules still apply."""
    now=feedback["counts"]
    k=item['operator']
    names=set(item['affected'])
    relevant=[f for f in feedback['failures'] if f['object'] in names or 'station' in names]
    first=min([f.get("start",0) for f in relevant if f["code"] not in ('reobserve','missing_landmark')]+[10**8])
    if k=='combined' and ('prop_surface' in now or 'finger_surface' in now):rank=0
    elif k=='register' and 'support' in now:rank=1
    elif k=='geometry' and ('prop_surface' in now or 'finger_surface' in now):rank=2
    elif k in ('register','local_pose') and 'registration' in now:rank=3
    elif k in ('contact_pose','sweep') and any(code in now for code in ('reach','contact_interval','acquisition','lift')):rank=4
    elif k=='solver' and 'convergence' in now:rank=5
    elif k in ('flex','flex_structure','dynamics'):rank=7
    else:rank=6
    return rank,first

def menu(data,options,attempts):
    # A collision proxy or unresolved F0 cannot identify friction or strap stiffness.
    before=classify(data['review'],data['graph'],data['row']['verdict'])
    forbidden=set()
    if any(x in before["counts"] for x in ("source","support","finger_surface","prop_surface","registration")):
        forbidden.update(('flex','flex_structure','dynamics'))
    choices=[o for o in options if o["operator"] not in forbidden]
    def key(o):
        rank,first=priority(o,before)
        return rank+3*attempts[o["operator"]],first
    return before,sorted(choices,key=key)

def jointly_registered(task,ep,result,options,seen):
    """Pool independent first-touch pose estimates; never use an object after a prior impact."""
    from copy import deepcopy
    from v12.tracking import names
    from v13 import lab,calibration,operators
    from v11 import environment
    origin=result['row']['config']
    poses=[x for x in options if x['operator']=='contact_pose' and not x['evidence']['measurement'].get('prior_interactions')]
    if not poses:return []
    order=names(task)
    c=deepcopy(poses[0]['config'])
    state=c['environment']
    chosen={}
    for p in poses:
        n=p['object']
        if n in chosen:continue
        other=p['config']['environment']
        if other['table_mm']!=state['table_mm'] or other['model']!=state['model']:continue
        state['layout'][order.index(n)]=deepcopy(other['layout'][order.index(n)])
        chosen[n]=p['evidence']
    if len(chosen)<2 or lab.fingerprint(c) in seen:return []
    state['evidence']='Multiple authorized first-contact measurements share one reset and a common support plane.'
    environment.validate(task,ep,state)
    pre=calibration.evaluate(task,ep,state,c['calibration'])
    if any(v['status']!='pass' for v in pre['rows'] if v['object'] in chosen):return []
    scope=['station'] if state['table_mm']!=origin['environment']['table_mm'] else list(chosen)
    item=operators.new_item('contact_pose','station','first touches',scope,
        'Joint F0-compatible registration across independent first contacts. Any lost protected evidence rejects the whole change.',
        chosen,c)
    item['invalidation']=graph.invalidate(result['graph'],scope)
    return [item]
