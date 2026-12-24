"""Source-only static contact proposals for authorized calibration recordings.

A failed event selects a target. Only F0 landmarks, SDK contact surfaces and
the recorded FK up to first closure supply coordinates. Solver poses and
future trajectories cannot move the reset. Screened distances are lower
bounds on separation along sampled axes, never evidence of a real pinch.
"""
from contextlib import nullcontext
from copy import deepcopy

import numpy as np
from scipy.spatial.transform import Rotation

from experiments.io import digest, load, plain, sha
from v11 import environment, hang, press, strict, watch
from v11.worker import adapter
from v12 import pose
from . import calibration

XY_MM=12.
ANGLE_DEG=6.


def _axes():
    k=np.arange(82)
    z=(k+.5)/len(k)
    phi=k*np.pi*(3-np.sqrt(5))
    r=np.sqrt(1-z*z)
    return np.vstack((np.eye(3),np.c_[r*np.cos(phi),r*np.sin(phi),z]))


def _separation(axes,a,b,translations):
    """Projection of A translated relative to B. Positive means disjoint."""
    x=a@axes.T
    y=b@axes.T
    d=translations@axes.T
    return np.maximum((x.min(0)-y.max(0)+d).max(1),(y.min(0)-x.max(0)-d).max(1))


def _search(residuals,xy):
    # Penalize any open side and large hypothetical interference. This is
    # a registration heuristic, not a change to contact or solver settings.
    d=np.maximum(residuals,0)**2+np.maximum(-residuals-.45,0)**2
    return .7*d.max((1,2))+.3*d.mean((1,2))+.01*(xy**2).sum(1)


def _grid():
    a=np.arange(-XY_MM,XY_MM+.1,1.)
    x,y=np.meshgrid(a,a)
    pts=np.c_[x.ravel(),y.ravel()]
    return pts[np.linalg.norm(pts,axis=1)<=XY_MM]


def _object(task,i):
    if task==5:
        from common import collision_data
        name,verts,_=collision_data(i)[1]
        if name!="post":raise ValueError("Unregistered rack component")
        return [1000.*verts.astype(float)]
    if task==39:
        if i>=5:
            from experiments.case_parts import parts
            return [1000.*vertices.astype(float) for vertices,_ in parts(i).values()]
        from geometry39 import convex
        return [1000.*convex(i)[0].astype(float)]
    from common import mesh
    return [np.asarray(mesh(i+3)[0],float)]


def _source(task,ep,case):
    if task==17:press.setup(ep)
    elif task==39:watch.setup()
    from arm21 import forward,fingers21,TRAVEL
    q=strict.source(case["obs"])
    params=case["fixed"].get("offset")
    if params is None:params=load(watch.CORE/"world39.json")["offset"]
    _,m=forward(q,params)
    tips=[np.asarray(items[0][0],float)*1000 for items in fingers21()]
    return q,m,tips,TRAVEL


def _first(task,ep,case,review,graph):
    """Preserve the first real miss and never relocate a later grasp to F0."""
    failed={(r["stage"],r["object"]) for r in review["gates"]["interaction"]["rows"] if r["status"]=="fail"}
    events={(r["stage"],r["object"]) for r in graph["events"] if r["status"]=="fail"}
    seen=set()
    ann=load(watch.source(ep)/"annotations.json")["events"] if task==39 else []
    for j,w in enumerate(case["windows"]):
        name=w["object"]
        key=(w["id"],name)
        if task==5 and key!=("rack_grasp","rack"):continue
        if name in seen:continue
        if task!=17:seen.add(name)
        if key not in events&failed:continue
        i=pose.NAMES[task].index(name)
        if task==39:
            entry=ann[j]
            if entry["outcome"]=="failed" or entry["expected_part"] not in ("case","body"):continue
            if entry["id"]!=w["id"] or entry["object"]!=i:raise ValueError("Mismatched acquisition annotations")
            bounds=entry["close"]
        elif task==5:
            # Registered closing band in v12.interaction.mugs.
            bounds=[w["start"],123]
        else:
            seen.add(name)
            bounds=[w["start"],w["peak_frame"]]
        yield i,w,bounds


def _samples(task,i,w,bounds,case,q,travel):
    side=int(w["arm"]=="right")
    if task==17:
        # Every press constrains a single fixed button center.
        return [(e["peak_frame"]-k,int(e["arm"]=="right")) for e in case["windows"]
                if e["button"]==i for k in (2,1,0)]
    a,b=bounds
    gap=q[a:b+1,7*side+6]*travel*2000
    nearest=int(np.flatnonzero(gap<=gap.min()+.5)[0])+a
    return [(f,side) for f in range(max(a,nearest-1),min(nearest+1,b)+1)]


def _screen(task,i,base,table,samples,m,tips,allow_yaw,fixed):
    """Measured pad footprint and SDK supports in the same mm frame."""
    raw=_object(task,i)
    xy=_grid()
    shifts=np.c_[xy,np.zeros(len(xy))]
    times=[]
    for frame,side in samples:
        ids=(2*side,2*side+1)
        axes=np.vstack((_axes(),m[frame,ids[0],:3,:3].T))
        pads=[tips[k]@m[frame,k,:3,:3].T+1000*m[frame,k,:3,3] for k in ids]
        times.append((axes,pads))
    results=[]
    for angle in ([0.,-3.,3.,-ANGLE_DEG,ANGLE_DEG] if allow_yaw else [0.]):
        rot=Rotation.from_euler("z",base[3]+angle,degrees=True)
        # The contact proxy uses a settled support, not the spawn clearance.
        z=table+(base[2]-.6 if task==39 and i>=5 else 0.)
        target=[rot.apply(points)+[*base[:2],z] for points in raw]
        margins=np.array([[np.minimum.reduce([_separation(ax,x,p,shifts) for x in target])
                          for p in pads] for ax,pads in times]).transpose(2,0,1)
        if task==17:
            # A shallow intersection is a stroke proxy. Use both fingertips
            # and the closest approach across each measured effort peak.
            stroke=-margins.reshape(len(xy),-1,6).min(axis=2)
            deficit=np.maximum(0.,fixed["threshold_mm"]-stroke)
            excessive=np.maximum(0.,stroke-fixed["stroke_mm"])
            score=(deficit**2+excessive**2).max(1)+.001*(xy*xy).sum(1)
        else:score=_search(margins,xy)
        score=score+.2*(angle/ANGLE_DEG)**2
        if not angle:
            ix=np.flatnonzero((xy==0).all(1))[0]
            nominal=float(score[ix])
            original=margins[ix].tolist()
        for j in np.argsort(score):
            if score[j]>=nominal-1.e-5:break
            results.append((float(score[j]),angle,*xy[j],margins[j]))
    return results,nominal,original


def propose(task:int,ep:int,env:dict,fit:dict,review:dict,graph:dict):
    """Provide ranked hypotheses only for calibrated source records."""
    environment.validate(task,ep,env)
    if not isinstance(fit,dict) or not fit.get("validated"):return []
    if ep not in (fit.get("episodes") or [fit.get("episode")]):return []
    if any((r.get("task"),r.get("episode"))!=(task,ep) for r in (graph,review)):
        raise ValueError("Mismatched evidence")
    if review["environment"]!=graph["environment_sha256"]:raise ValueError("Mismatched reviews")
    pre=calibration.evaluate(task,ep,env,fit)
    if not pre.get("registration_applied") or pre["calibration"]["status"]!="pass":return []
    case=adapter(task).case(ep)
    base=environment.baseline(task,ep)
    cams,_,_=calibration._resolve(task,ep,fit)
    result=[]
    marks=calibration.sources(task,ep)[1]
    with (hang._modules() if task==5 else nullcontext()):
        q,m,tips,travel=_source(task,ep,case)
        for i,w,bounds in _first(task,ep,case,review,graph):
            mark=pre["rows"][i]["metrics"]
            if "reference_xy_at_z_mm" not in mark or marks[i].get("missing"):continue
            samples=_samples(task,i,w,bounds,case,q,travel)
            p=env["layout"][i]
            candidates,cost,orig=_screen(task,i,p,env["table_mm"],samples,m,tips,
                                        "yaw_error_deg" in mark,case["fixed"])
            ranked=sorted(candidates,key=lambda x:x[:4])
            for v,angle,dx,dy,new in ranked:
                test=deepcopy(env)
                row=test["layout"][i]
                row[0]+=float(dx);row[1]+=float(dy);row[3]+=float(angle)
                if np.linalg.norm(np.array(row[:2])-mark["reference_xy_at_z_mm"])>pose.LIMITS["overhead_xy_mm"]:continue
                try:environment.validate(task,ep,test,base)
                except ValueError:continue
                xyz=np.asarray(row[:3],float)
                xyz[2]+=env["table_mm"]
                rot=Rotation.from_euler("z",row[3],degrees=True).as_matrix()
                item=calibration._check(marks[i],cams,xyz,rot,i,None,xyz,[],pre["calibration"])
                if item["status"]!="pass":continue
                item=calibration.evaluate(task,ep,test,fit)["rows"][i]
                if item["status"]!="pass":continue
                test["evidence"]=f"F0 landmarks and measured FK at {w['id']}. Static contact screening, no trajectory correction."
                result.append(plain(dict(environment=test,object=w["object"],stage=w["id"],evidence=dict(
                    source_sha256=sha(case["obs"]),source_state_sha256=strict.signature(q),
                    recorded_frames=[f for f,_ in samples],body=w["object"],task=task,episode=ep,
                    score_before=cost,score_after=v,delta_xy_yaw=[dx,dy,angle],
                    pre_separation_mm=orig,post_separation_mm=new,overhead_px=item["metrics"]["overhead_px"],
                    prior_interactions=[e["id"] for e in graph.get("edges",[]) if
                          w["object"] in (e["a"],e["b"]) and e["kind"]=="between_objects"
                          and e["start"]<bounds[0]],
                    aperture_limited=bool(task!=17 and new.max()>2.),
                    search_xy_radius_mm=XY_MM,search_yaw_deg=ANGLE_DEG if "yaw_error_deg" in mark else 0.,
                    wrist_px=item["metrics"].get("wrist_px"),counterfactual_reset=review["environment"]!=digest(env),
                    caveat="Sampled support gaps at F0 geometry are proxies. Recheck dynamic impulses and repeated events in full replay."))))
                break
            if len(result)==3:break
    return result
