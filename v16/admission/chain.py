"""Attribute an unintended pre-grasp shift to the earliest observed physical partner."""
from pathlib import Path
import numpy as np
from v11 import strict
from v11.metric import check
from v12.tracking import groups,names
from v12.pose import LIMITS

def incident(xy,hits,objects,first,rate,drift_limit):
    """Record the first origin movement before activation, and recent incident impulses.

    A contact path is diagnostic evidence for a counterfactual trial.
    It cannot establish what the real robot touched.
    """
    n=xy.shape[0]
    check(xy.ndim==3 and xy.shape[2]==2 and len(hits)==(n-1)*rate+1 and rate>=1
          and np.isfinite(xy).all() and np.isfinite(hits).all() and (hits>=0.).all(),'Incorrect motion or impulse clock')
    events=[]
    for target,until in first.items():
        check(target in objects and 0<=until<n,'Unknown trigger')
        body=objects[target][0]
        delta=xy[:until+1,body]-xy[0,body]
        distance=np.linalg.norm(delta,axis=1)
        crossing=np.flatnonzero(distance>drift_limit)
        if not crossing.size:continue
        frame=int(crossing[0])
        start=max(0,(frame-3)*rate+1)
        stop=frame*rate+1
        imp=hits[start:stop,objects[target],:].sum(axis=1)
        incoming=[]
        for other,ids in objects.items():
            if other==target:continue
            signal=imp[:,ids].sum(1)
            x=np.flatnonzero(signal>1e-6)
            if len(x):
                incoming.append(dict(partner=other,first_frame=(start+int(x[0]))/rate,
                                     impulse_Ns=float(signal.sum())))
        incoming.sort(key=lambda j:(-j['impulse_Ns'],j['partner']))
        events.append(dict(object=target,drift_frame=frame,until_frame=until,
                        shift_mm=delta[-1].tolist(),distance_mm=float(distance[-1]),contacts=incoming))
    # Follow only strictly earlier edges. A simultaneous collision is not a
    # directed cause. An unresolved or robot-only disturbance has no asset root.
    paths={}
    for ev in sorted(events,key=lambda a:(a['drift_frame'],a['object'])):
        obj=ev['object']
        path=[obj]
        if ev['contacts']:
            x=ev['contacts'][0]['partner']
            prev=paths.get(x)
            if prev and prev['drift_frame']<ev['drift_frame'] and obj not in prev['path']:
                path=[*prev['path'],obj]
            else:path=[x,obj]
        ev['path']=path
        paths[obj]=ev
    return sorted(events,key=lambda a:(a['drift_frame'],a['object']))

def observations(task,plan,folder):
    mapping=groups(task)
    objects={key:mapping[key] for key in names(task)}
    first={}
    for e in plan.events:
        label=names(task)[e['object']]
        first.setdefault(label,e['onset'])
    with np.load(folder/'states.npz',allow_pickle=False) as data:
        x=data['pose'][:,:,:2].astype(float)*1000.
        check(np.array_equal(data['q'],plan.q),'Different robot motion')
    hit=folder/'hits.npz'
    with np.load(hit if hit.is_file() else folder/'substeps.npz',allow_pickle=False) as z:
        signals=z['imp']
    rate=1 if hit.is_file() else strict.STEPS[task]
    limit=LIMITS['settle_xy_mm']
    rows=incident(x,signals,objects,first,rate,limit)
    return dict(rate_hz=30*rate,drift_trigger_mm=limit,events=rows,
                meaning='First pre-approach shift and incident contacts within three frames. Causal hypotheses only.')

def upstream(order,labels,events):
    """Prefer the upstream source of a cascade over a displaced bystander."""
    priority=[]
    for e in events:
        path=e['path']
        if len(path)<2:continue
        root=labels.index(path[0])
        if root in order and root not in priority:priority.append(root)
    return [*priority,*(i for i in order if i not in priority)]
