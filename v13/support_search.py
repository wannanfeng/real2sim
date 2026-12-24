"""Initial support search for insufficient reach, using only authorized calibration windows.

Find one constant worktop correction and one XY residual per button for
all recordings. The dome clearance is only a ranking proxy. The active
collision model, measured grippers, timing and material remain fixed.
"""
from functools import lru_cache
from copy import deepcopy
import numpy as np

from experiments.io import plain,digest
from v11 import fit_press,environment
from v12 import pose
from . import calibration

STEP_MM=.25

@lru_cache(maxsize=16)
def _sweeps(ep):
    xy=fit_press._grid(step=1.)
    case,layout,gaps=fit_press._sweep(ep,xy)
    ids=np.asarray([w["button"] for w in case["windows"]])
    return case,layout,xy,gaps,ids


def _feasible(cams,marks,base,i,h,centers):
    mark=marks[i]
    if mark.get("uv") is None:return np.zeros(len(centers),bool)
    origin=np.broadcast_to(base[i,:3],(len(centers),3)).copy()
    origin[:,2]+=h
    origin[:,:2]+=centers
    pt=origin+[0.,0.,mark["local_z"]]
    top=cams["overhead"]
    uv=top.project(pt)
    norm=lambda z:np.linalg.norm(z,axis=1)
    valid=norm(uv-mark["uv"])<=pose.LIMITS["overhead_px"]-.15
    valid&=norm(pt[:,:2]-top.plane(mark["uv"],pt[0,2])[0,:2])<=pose.LIMITS["overhead_xy_mm"]-.4
    if mark.get("wrist"):
        view,px=mark["wrist"]
        p=origin+mark["wrist_local"] if "wrist_local" in mark else pt
        valid&=norm(cams[view].project(p)-px)<=pose.LIMITS["wrist_px"]-.3
    return valid


def propose(task,eps,configs,data):
    if task!=17 or not eps:return None
    if any(r["row"]["episode"]!=e or r["row"]["split"]!="calibration" for e,r in zip(eps,data,strict=True)):
        raise ValueError("Only the active role's physical calibration results are admissible")
    if any(r["review"]["gates"]["interaction"]["status"]=="unknown" for r in data):return None
    rows=[x for r in data for x in r["review"]["gates"]["interaction"]["rows"]]
    if not rows or sum(r["metrics"]["peak_travel_mm"]<.5 for r in rows)<.6*len(rows):return None
    # A missing grasp and an actual successful press are never mass or spring observations here.
    bank=[]
    for ep in eps:
        c=configs[ep];fit=c["calibration"]
        if not fit or not fit.get("validated") or ep not in (fit.get("episodes") or [fit.get("episode")]):return None
        if c["environment"]["layout"]!=environment.baseline(17,ep) or c["environment"]["table_mm"]!=0.:return None
        cams,levels,_=calibration._resolve(17,ep,fit)
        case,base,xy,gaps,ids=_sweeps(ep)
        bank.append((cams,calibration.sources(17,ep)[1],base,gaps,ids,levels))
    target=case["fixed"]["threshold_mm"]
    max_travel=case["fixed"]["stroke_mm"]
    release=case["fixed"]["release_mm"]
    results=[]
    for height in np.arange(1.,min(fit_press.HEIGHT_MM,environment.LIMITS[17][1])+.01,STEP_MM):
        if any(pose._plane(x[-1],height)["status"]!="pass" for x in bank):continue
        poses=[];loss=0.;predicted=0
        for j in range(3):
            feasible=np.ones(len(xy),bool)
            costs=np.zeros(len(xy))
            hits=np.zeros(len(xy))
            for cams,marks,base,gap,ids,levels in bank:
                feasible&=_feasible(cams,marks,base,j,height,xy)
                event=gap[ids==j]
                if not len(event):continue
                near,far,end=(height-event).transpose(1,0,2)
                deficit=np.maximum(0,target+.35-near)
                excess=np.maximum(0,np.maximum(near,far)-(max_travel-.25))
                trapped=np.maximum(0,end-(release-.35))
                error=np.minimum(deficit**2,6.)+3*excess**2+4*trapped**2
                costs+=np.mean(error,axis=0)
                hits+=np.sum((near>=target+.2)&(np.maximum(near,far)<max_travel)&(end<release),axis=0)
            if not feasible.any():break
            objective=costs+.001*np.sum(xy**2,axis=1)-.12*hits
            chosen=int(np.argmin(np.where(feasible,objective,np.inf)))
            poses.append(xy[chosen]);loss+=objective[chosen];predicted+=int(hits[chosen])
        if len(poses)==3:results.append((float(loss),-predicted,float(height),np.stack(poses)))
    for loss,neg_count,h,offsets in sorted(results,key=lambda x:x[:3]):
        proposed=deepcopy(configs)
        for ep,c in proposed.items():
            env=c["environment"]
            env["table_mm"]=h
            env["evidence"]="Single static support and offsets from calibrated F0 views and repeated training contact sweeps."
            for i,v in enumerate(offsets):
                env["layout"][i][:2]=list(map(float,np.array(env["layout"][i][:2])+v))
            environment.validate(task,ep,env)
            check=calibration.evaluate(task,ep,env,c["calibration"])
            if check["status"]!="pass" or not check.get("registration_applied"):break
        else:
            return {ep:plain(c) for ep,c in proposed.items()},plain(dict(scope=eps,height_mm=h,offsets_mm=offsets,screening_loss=loss,
                predicted_windows=-neg_count,total_windows=len(rows),feasible_heights=len(results),
                source="Spatially checked camera constraints and registered joint sweeps. Full replay required.",
                before=[digest(configs[e]) for e in eps]))
    return None
