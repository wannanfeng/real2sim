"""Conservative press registration with one static cap pose per repeated action.

The archived dome approximation predicts *changes* to the measured-sample
sweeps only. An incumbent's solved peak and boundary stroke anchor each
prediction. The physical solver and the unchanged wrist checks decide whether
the proposal survives. No per-event command, cap transform or force is emitted.
"""
from copy import deepcopy

import numpy as np

from experiments.io import digest,plain,sha
from v11 import environment,fit_press,press
from . import calibration


def _residuals(rows,case):
    windows=case["windows"]
    if len(rows)!=len(windows) or not rows:return None
    for r,w in zip(rows,windows,strict=True):
        if (r["stage"],r["object"],r["start"],r["end"])!=(w["id"],w["object"],w["start"],w["end"]):
            raise ValueError("Unaligned contact evidence")
        if r["status"]=="unknown":return None
        if any(not isinstance(r["metrics"].get(k),(int,float)) or not np.isfinite(r["metrics"][k])
               for k in ("peak_travel_mm","end_travel_mm")):return None
    return (np.array([w["button"] for w in windows]),
            np.array([r["status"]=="pass" for r in rows]),
            np.array([r["metrics"]["peak_travel_mm"] for r in rows]),
            np.array([r["metrics"]["end_travel_mm"] for r in rows]))


def _candidates(ep,env,case,pre,rows):
    facts=_residuals(rows,case)
    if facts is None:return
    ids,passed,peaks,ends=facts
    cfg=case["fixed"]
    trigger,travel,release=cfg["threshold_mm"],cfg["stroke_mm"],cfg["release_mm"]
    base=np.array(environment.baseline(17,ep))[:3,:2]
    initial=np.array(env["layout"])[:3,:2]
    prior=initial-base
    # All candidates stay inside the FK broadphase radius. A support adjustment
    # changes every cap, and is only explored if some press actually failed.
    if np.any(np.linalg.norm(prior,axis=1)>fit_press.RADIUS_MM):return
    uv=fit_press._grid(.25)
    uv=uv[(np.linalg.norm(uv,axis=1)<=4.)&(np.linalg.norm(uv,axis=1)>0)]
    dz=np.array([0.]) if passed.all() else np.arange(-.25,.251,.05).round(3)
    active=[]
    for i,anchor in enumerate(pre["rows"][:3]):
        use=ids==i
        if not use.any() or (anchor["status"]!="fail" and passed[use].all()):continue
        m=anchor["metrics"]
        if "residual_xy_mm" not in m:continue
        active.append((i,use,np.asarray(m["residual_xy_mm"])))
    if not active:return
    all_xy=np.vstack([prior]+[prior[i]+uv for i,_,_ in active])
    _,_,gap=fit_press._sweep(ep,all_xy)
    old=gap[np.arange(len(ids)),:,ids]
    if not np.isfinite(gap).all() or np.any(old[:,0]>=fit_press.NO_SAMPLE):return
    for j,(i,use,offset) in enumerate(active):
        xy=prior[i]+uv
        dist=np.linalg.norm(uv,axis=1)
        improvement=np.linalg.norm(offset)-np.linalg.norm(offset+uv,axis=1)
        old_margin=np.minimum(peaks-trigger,travel-peaks)
        # Limit a pose-only move when any of the prior repetitions has a
        # small margin. This is an engineering trust radius, not a fitted label.
        margin=np.min(old_margin[use&passed],initial=1.)
        radius=float(np.clip(margin*12.,.5,4.))
        prev=old[use,:,None]
        updated=gap[use,:,3+j*len(uv):3+(j+1)*len(uv)]
        d_peak=prev[:,0]-updated[:,0]
        d_early=prev[:,1]-updated[:,1]
        d_end=np.maximum(env["table_mm"]-updated[:,2],0.)-np.maximum(env["table_mm"]-prev[:,2],0.)
        def full(x):
            delta=np.zeros((len(rows),len(uv)))
            delta[use]=x
            return delta
        valid=(np.linalg.norm(xy,axis=1)<=fit_press.RADIUS_MM)&(updated[:,0]<fit_press.NO_SAMPLE).all(axis=0)
        if pre["rows"][i]["status"]=="fail":valid&=improvement>0
        peak=peaks[:,None]+full(d_peak)
        exit_stroke=ends[:,None]+full(d_end)
        # Prefer improvements seen in every repetition, with weak penalties
        # for large changes to the timing and response outside the peak.
        best=[]
        for h in dz:
            predicted=peak+h
            closing=exit_stroke+h
            reserve=np.clip(old_margin*.35,0,.05)
            protects=((predicted>=trigger+reserve[:,None])&(predicted<=travel-reserve[:,None])&
                      (closing<release))[passed].all(axis=0)
            loss=(np.maximum(trigger+.1-predicted,0.)**2+
                  np.maximum(predicted-travel+.1,0.)**2+np.maximum(closing-release+.1,0.)**2).sum(axis=0)
            cost=100.*loss+2.*np.abs(d_early).max(axis=0)+2.*np.abs(d_peak).max(axis=0)+4.*abs(h)-improvement
            for scale in (1.,.6,1.4):
                options=np.flatnonzero(valid&protects&(dist<=radius*scale))
                if not len(options):continue
                k=int(options[cost[options].argmin()])
                best.append((scale,float(cost[k]),k,float(h),predicted[:,k],closing[:,k]))
        visited=set()
        order={1.:0,.6:1,1.4:2}
        for _,cost,k,h,predicted,closing in sorted(best,key=lambda z:(order[z[0]],z[1])):
            if (k,h) in visited:continue
            visited.add((k,h))
            new=deepcopy(env)
            new["layout"][i][:2]=(initial[i]+uv[k]).round(5).tolist()
            new["table_mm"]=round(env["table_mm"]+h,6)
            new["evidence"]="F0 overhead center, measured FK sweep and incumbent travel margins across all press events."
            try:environment.validate(17,ep,new)
            except ValueError:continue
            target=np.flatnonzero(use)
            weakest=int(target[old_margin[use].argmin()])
            notes=dict(object=press.BUTTONS[i],xy_mm=uv[k],table_delta_mm=h,overhead_improvement_mm=improvement[k],
                       all_stages=[w["id"] for w in case["windows"]],peak_before_mm=peaks.round(5),
                       predicted_peak_mm=predicted.round(5),predicted_boundary_mm=closing.round(5),
                       trust_radius_mm=radius,substeps=fit_press.SUB,source_sha256=sha(case["obs"]),
                       source="Recorded follower sweep and response. The dome proxy is only a candidate screen.")
            yield dict(environment=new,object=press.BUTTONS[i],stage=case["windows"][weakest]["id"],evidence=notes)


def propose(task,ep,env,fit,review):
    """Use calibration roles only. No future contact evidence from held-out episodes."""
    if task!=17 or not isinstance(fit,dict) or not fit.get("validated"):return []
    if ep not in (fit.get("episodes") or [fit.get("episode")]):return []
    if (task,ep,digest(env))!=(review["task"],review["episode"],review["environment"]):
        raise ValueError("Wrong calibration trial")
    environment.validate(task,ep,env)
    pre=calibration.evaluate(task,ep,env,fit)
    if not pre.get("registration_applied") or pre["calibration"]["status"]!="pass":return []
    case=press.case(ep)
    output=[]
    counts={}
    for item in _candidates(ep,env,case,pre,review["gates"]["interaction"]["rows"]):
        key=item["object"]
        if counts.get(key,0)>=3:continue
        revised=calibration.evaluate(task,ep,item["environment"],fit)
        if not revised.get("registration_applied") or revised["calibration"]["status"]!="pass":continue
        if any(x["status"]=="pass" and y["status"]!="pass" for x,y in zip(pre["rows"],revised["rows"],strict=True)):continue
        output.append(plain(item))
        counts[key]=counts.get(key,0)+1
    return output
