"""F0 desk and wrist registration. The physical robot and its clock are immutable.

The desk edge prior fixes the height gauge for two sparse surface fits. A
plane alone cannot identify in-plane translation, camera twist, sensor depth
bias or an error in the robot machining. Only the observable projection is
estimated. All tests are on disjoint profile or image blocks. This is an
effective registration in measurement space, never an edit of robot FK.
"""
from copy import deepcopy
from functools import lru_cache
from pathlib import Path
import subprocess

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from experiments.io import digest,plain
from v11 import environment
from v12 import pose
from v12.pose_sources import sources
from . import calib_planes as planes

ISSUES=(OSError,ValueError,TypeError,IndexError,KeyError,RuntimeError,
        FloatingPointError,np.linalg.LinAlgError,subprocess.SubprocessError)
NOTE=("Effective wrist plane correction only. The overhead desk width sets height. "
      "In-plane eye offsets, twist, depth scale and mechanical base errors are "
      "unidentified. Spatial holdout on F0 is not a held-out episode.")
SCOPE=("Free upright props use XY and supported yaw only. Roll and pitch are "
       "constrained by the SDK support pose. A single desk height moves all "
       "supports. Round caps, passive numerals and unresolved yaw stay locked.")


@lru_cache(maxsize=24)
def _local(task,ep):
    source=planes.receipt(task,ep)
    cams,support,record=planes.observations(task,ep)
    manifest=dict(status="pass",validated=True,task=task,episode=ep,source_frame=0,
                  method=planes.METHOD,source_sha256=source,note=NOTE,scope=SCOPE,
                  max_tilt_deg=planes.MAX_TILT_DEG,max_offset_mm=planes.MAX_OFFSET_MM,
                  **record)
    return manifest,cams,support


def fit(task:int,ep:int,env:dict):
    """Fit a camera manifest, without consulting proposed positions or results."""
    environment.validate(task,ep,env)
    try:
        return deepcopy(_local(task,ep)[0])
    except ISSUES as exc:
        return dict(task=task,episode=ep,method=planes.METHOD,source_frame=0,
                    validated=False,status="unknown",note=NOTE,
                    reason=type(exc).__name__+" "+str(exc)[:160])


def combine(fits):
    """Freeze one local-camera transform per wrist for same-task transfer."""
    if not fits or len({x["task"] for x in fits})!=1:
        raise ValueError("Use same-task training episodes only")
    task=fits[0]["task"]
    eps=sorted(x["episode"] for x in fits)
    if len(set(eps))!=len(eps) or any(x is None for x in eps):
        raise ValueError("Expected distinct source recordings")
    if any(not x.get("validated") for x in fits):
        return dict(task=task,episode=None,episodes=eps,method=planes.METHOD,
                    status="unknown",validated=False,reason="Incomplete training views")
    ordered=sorted(fits,key=lambda x:x["episode"])
    if any(digest(m)!=digest(_local(task,m["episode"])[0]) for m in ordered):
        raise ValueError("Changed training calibration")
    shared={k:{f:np.median([m["transforms"][k][f] for m in ordered],axis=0)
               for f in ("rotation_rad","translation_mm")} for k in planes.WRISTS}
    # A single mount hypothesis must also work on the training views.
    result=plain(dict(task=task,episode=None,episodes=eps,method=planes.METHOD,
                      source_frame=0,transforms=shared,input_sha256=[digest(x) for x in ordered],
                      note=NOTE,scope=SCOPE))
    try:
        tests={}
        for ep in eps:
            record=_transfer(task,ep,_key(result))[2]
            tests[str(ep)]=record["validation"]
        return dict(result,status="pass",validated=True,validation=tests)
    except ISSUES as exc:
        return dict(result,validated=False,status="unknown",reason=str(exc)[:160])


def _key(m):
    return tuple(tuple(m["transforms"][k][f]) for k in planes.WRISTS
                 for f in ("rotation_rad","translation_mm"))


@lru_cache(maxsize=96)
def _transfer(task,ep,key):
    change={k:dict(rotation_rad=key[2*i],translation_mm=key[2*i+1])
            for i,k in enumerate(planes.WRISTS)}
    # Use the new demonstration's F0 for independent validation only.
    planes.receipt(task,ep)
    return planes.observations(task,ep,change)


def _resolve(task,ep,m):
    if not isinstance(m,dict) or not m.get("validated") or m.get("status")!="pass":
        raise ValueError("Missing validated support registration")
    if m["task"]!=task or m["method"]!=planes.METHOD:
        raise ValueError("Mismatched station or registration method")
    if m["episode"] is not None:
        expected,cams,levels=_local(task,m["episode"])
        if digest(m)!=digest(expected):raise ValueError("Changed source calibration")
        if m["episode"]==ep:return cams,levels,expected
    else:
        expected=combine([_local(task,k)[0] for k in m["episodes"]])
        if digest(m)!=digest(expected):raise ValueError("Changed shared calibration")
    return _transfer(task,ep,_key(m))


def _landmarks(mark,index):
    """Raw pixels, local metric features and axis observability at reset."""
    if mark["uv"] is None:return None
    xyz=[[0.,0.,mark["local_z"]]]
    uv=[mark["uv"]]
    period=360.
    if "features" in mark:
        xyz.extend(mark["features"])
        uv.extend(mark["feature_uv"])
    elif "ends" in mark:
        vals=(-151.,99.7) if index==5 else (-145.,95.5)
        xyz.extend([[x,0.,0.] for x in vals])
        uv.extend(mark["ends"])
    elif "corners" in mark:
        period=180.
        xyz.extend([[-142.5,85.,110.],[142.5,85.,110.],
                    [142.5,-85.,110.],[-142.5,-85.,110.]])
        uv.extend(mark["corners"])
    return np.asarray(xyz,float),np.asarray(uv,float),period


def _register(task,cams,marks,base,prior,height):
    """Constrained robust bundle of overhead F0 point correspondences.

    Unused wrist image landmarks check a proposal independently of the
    overhead fit. The same object transform moves every feature. Unsupported
    axes remain at their source orientation. Never fit to contact outcomes.
    """
    layout=deepcopy(prior)
    xy_limit,_,angle_limit=environment.LIMITS[task]
    top=cams["overhead"]
    for i,mark in enumerate(marks):
        data=_landmarks(mark,i)
        if data is None or task==17 and i>=3:continue
        source,observed,period=data
        initial=np.asarray(base[i],float)
        z=initial[2]+height
        local=np.array([*layout[i][:2],layout[i][3]],float)
        free=bool(angle_limit>0 and len(source)>1 and not mark.get("missing"))
        if period==180:
            current=source@Rotation.from_euler("z",local[2],degrees=True).as_matrix().T+[0.,0.,z]
            estimate=top.project(current+[*local[:2],0.])[1:]
            sequence=observed[1:]
            branch=min((np.roll(sequence,k,axis=0) for k in (0,2)),
                       key=lambda a:float(np.linalg.norm(estimate-a)))
            observed=np.vstack([observed[0],branch])
        def residual(x):
            angle=x[2] if free else local[2]
            model=source@Rotation.from_euler("z",angle,degrees=True).as_matrix().T+[x[0],x[1],z]
            # Center and feature errors share pixels. Do not triple count them.
            pix=(top.project(model)-observed)/2.
            return np.r_[pix.ravel(),(x[:2]-local[:2])/xy_limit,
                         pose._error(angle,local[2],period)/max(angle_limit,1.)]
        lower=np.maximum(initial[:2]-xy_limit,[0,0])
        upper=np.minimum(initial[:2]+xy_limit,[1200,610])
        seed=np.clip(local[:2],lower,upper)
        if free:
            lower=np.r_[lower,initial[3]-angle_limit]
            upper=np.r_[upper,initial[3]+angle_limit]
            seed=np.r_[seed,initial[3]+pose._error(local[2],initial[3])]
        sol=least_squares(residual,seed,bounds=(lower,upper),loss="soft_l1",f_scale=1.)
        if not sol.success:continue
        delta=sol.x[:2]-initial[:2]
        xy=initial[:2]+delta*min(1.,(xy_limit-1.e-5)/max(np.linalg.norm(delta),1.e-8))
        layout[i][:2]=np.round(xy,5).tolist()
        if free:layout[i][3]=float(np.round(sol.x[2],6))
    return layout


def propose(task:int,ep:int,env:dict,fit):
    """A data-derived hypothesis at a supported height, plus an alternate."""
    base=environment.baseline(task,ep)
    environment.validate(task,ep,env,base)
    try:
        cams,levels,record=_resolve(task,ep,fit)
        measured=round(float(record["desk"]["height_mm"]),5)
        marks=sources(task,ep)[1]
    except ISSUES:
        return []
    heights=[measured]
    # Preserve the existing global support if it is independently compatible.
    if pose._plane(levels,env["table_mm"])["status"]=="pass":
        heights.insert(0,env["table_mm"])
    options=[]
    for h in dict.fromkeys(heights):
        layout=_register(task,cams,marks,base,env["layout"],h)
        option=dict(layout=layout,table_mm=h,model=deepcopy(env["model"]),
                    evidence="Observed overhead features at F0 and independent desk width. "
                             "Held-out wrist landmarks test signed residuals. "+SCOPE)
        options.append(environment.validate(task,ep,option,base))
    return options


def _check(mark,cams,xyz,rot,index,settled,initial,missing,cal):
    """Preserve the v12 pose thresholds and exact origin/feature definitions."""
    uncertain=list(missing)
    failed=[]
    if cal["status"]=="unknown":uncertain.append(cal["reason"])
    if cal["status"]=="fail":failed.append(cal["reason"])
    if mark.get("missing"):uncertain.append(mark["missing"])
    try:
        m=pose._metrics(mark,cams,xyz,rot,index,settled)
    except ValueError as exc:
        m={}
        uncertain.append(str(exc))
    if settled is not None:
        d=xyz-initial
        m.update(settle_xy_mm=float(np.linalg.norm(d[:2])),settle_z_mm=abs(float(d[2])))
    if "overhead_px" not in m:uncertain.append("Missing F0 center")
    checks={k:pose.LIMITS["yaw_deg" if k=="yaw_error_deg" else k] for k in m if k in
            ("overhead_px","overhead_xy_mm","wrist_px","feature_px","yaw_error_deg",
             "tilt_deg","settle_xy_mm","settle_z_mm","cap_alignment_mm")}
    for k,limit in checks.items():
        if not np.isfinite(m[k]) or m[k]>limit:
            target=uncertain if mark.get("missing") and k in ("settle_xy_mm","settle_z_mm","tilt_deg") else failed
            target.append(f"{k} {m[k]:.3f} > {limit:g}")
    m["limits"]=checks
    return dict(object=mark["name"],source=mark["source"],
                reason=". ".join(failed+uncertain) or "Visible reset landmarks within limits",
                status="fail" if failed else "unknown" if uncertain else "pass",metrics=m)


def evaluate(task:int,ep:int,env:dict,fit,run:Path|None=None):
    """Check all independent pose witnesses. No trial, gate or solver drives fit."""
    raw=pose.evaluate(task,ep,env,run)
    try:
        cams,levels,record=_resolve(task,ep,fit)
        _,marks,hashes,_,missing=sources(task,ep)
        xyz,rot,initial,_,settled=pose._poses(task,env,run)
        if [x["name"] for x in marks]!=pose.NAMES[task]:
            raise ValueError("Unregistered object IDs")
        cal=pose._plane(levels,env["table_mm"])
        cal.update(source="F0 calibrated wrist planes checked on independent spatial blocks",
                   desk=record["desk"],validation=record["validation"],
                   raw=raw.get("calibration"),registration_sha256=digest(fit))
        rows=[_check(m,cams,xyz[i],rot[i],i,settled,initial[i],missing,cal)
              for i,m in enumerate(marks)]
        camera_data={k:dict(K=v.k,distortion=v.d,R=v.r,t_mm=v.t) for k,v in cams.items()}
        for r,old in zip(rows,raw["rows"],strict=True):
            r["metrics"]["raw_wrist_px"]=old["metrics"].get("wrist_px")
        return plain(dict(status=pose._status(rows),rows=rows,calibration=cal,limits=pose.LIMITS,
                     phase="settled" if run is not None else "preflight",source_frame=0,
                     frame_sha256=hashes,source_digest=planes.receipt(task,ep),
                     camera_digest=digest(plain(camera_data)),registration_applied=True,note=NOTE))
    except ISSUES as exc:
        return dict(raw,registration_applied=False,registration_reason=type(exc).__name__+" "+str(exc)[:180])
