"""Build bounded asset registration hypotheses from the measured reach and surface sweep."""
from copy import deepcopy
import numpy as np
from scipy.spatial.transform import Rotation
from experiments.io import load,plain
from v11 import environment
from v12 import pose
from v13 import calibration
from v15.guarded.registration import Guard,token,losses
from . import flight,sweep

def height_grid(guard):
    limit=environment.LIMITS[guard.task][1]
    heights=np.arange(-limit,limit+.1,.25)
    good=[float(h) for h in heights if pose._plane(guard.levels,h)['status']=='pass']
    if not good:return []
    h0=guard.orig['table_mm']
    center=float(np.median(good))
    return list(dict.fromkeys(([h0] if h0 in good else [])+
        [good[round(q*(len(good)-1))] for q in (.5,.75,.95,1.,.25,0.)]))

def candidates(guard,plan,home):
    """Calculate a static signature for each first attempt. Never reset for a later attempt."""
    with np.load(home/'states.npz',allow_pickle=False) as z:initial=z['pose'][0].astype(float)
    targets={}
    used=set()
    for event in plan.events:
        i=event['object']
        if i in used:continue
        used.add(i)
        if event['expect']!='transport' or event['signal']=='unresolved':continue
        if guard.marks[i].get('uv') is not None:targets[i]=event
    if not targets:return {}
    h0=guard.orig['table_mm']
    grid=height_grid(guard)
    prior=guard.orig['layout']
    mapped={h:calibration._register(guard.task,guard.cams,guard.marks,guard.base,prior,h) for h in grid}
    x,y=np.mgrid[-16:16.1:1.5,-16:16.1:1.5]
    delta=np.vstack([np.zeros((1,2)),np.c_[x.ravel(),y.ravel()]])
    out={}
    for i,event in targets.items():
        ref=prior[i]
        point=np.asarray(ref[:2])
        mark=guard.marks[i]
        parts=sweep.sections(home,i,event['part'])
        choices={}
        for h in grid:
            # Reflect a free settle observed in the nominal scene, never later contacts.
            offsets=np.c_[delta,np.full(len(delta),h-h0)]
            ticks,gaps=sweep.sweep(plan,event,parts,initial[i],offsets)
            score=sweep.cost(ticks,gaps,event)
            residual=score[0]
            overhead=guard.cams['overhead']
            height=ref[2]+h+mark['local_z']
            observed=overhead.plane(mark['uv'],height)[0,:2]
            error=np.linalg.norm(point+delta-observed,axis=1)
            loss=score+.035*error+.012*np.linalg.norm(delta,axis=1)
            order=np.argsort(loss,kind='stable')
            options=[]
            for k in order:
                if error[k]>11.9:continue
                xy=point+delta[k]
                if any(np.linalg.norm(xy-r['line'][:2])<1.94 for r in options):continue
                line=deepcopy(ref)
                line[:2]=xy.round(5).tolist()
                refyaw=mapped[h][i][3]
                yaws=[line[3]] if mark.get('missing') else [line[3],refyaw]
                valid=[]
                for yaw in dict.fromkeys(yaws):
                    v=line[:3]+[yaw]
                    margin=guard.overhead(i,v,h)
                    if margin>1. and guard.nominal[i]['status']!='fail':continue
                    row=guard.row(i,np.r_[xy,h+v[2]],Rotation.from_euler('z',yaw,degrees=True).as_matrix(),h)
                    if losses([guard.nominal[i]],[row]):continue
                    valid.append((margin,v))
                if not valid:continue
                margin,line=min(valid)
                options.append(dict(line=line,risk=float(score[k]),rank=float(loss[k]),image_margin=margin,
                                    gap_at_load_mm=gaps[ticks==event['load'],k,:][0].round(3).tolist()))
                if len(options)==5:break
            choices[h]=dict(nominal_risk=float(residual),candidates=options,
                              nominal_at_load_mm=gaps[ticks==event['load'],0,:][0].round(3).tolist())
        out[i]=dict(name=event['name'],part=event['part'],top_mm=float(initial[i,2]*1000.+max(x[:,2].max() for x in parts)),heights=choices)
    return out
