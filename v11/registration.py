"""Project bounded reset parameters into a static scene before a single physics step.

A trial can change the registration and physical coefficients, never the robot.
In a multi-episode study the same residual calibration transfers to the initial
observation of each recording. Modelers see geometry cues from training only.
"""
from copy import deepcopy
from contextlib import nullcontext
from pathlib import Path
import numpy as np
from experiments.io import plain,load,digest
from . import environment as env,strict
from .metric import check

OBJECTS={17:["left","middle","confirm"],5:["rack","white_mug","pink_mug"],
         39:["figurine_2","figurine_1","green_bell_pepper","yellow_bell_pepper","red_bell_pepper",
             "black_smartwatch","red_band_watch","yellow_band_watch","blue_bin","orange_bin","yellow_bin"]}


def extend(prior,scope=None):
    reg=deepcopy(prior)
    task=prior["task"]
    xy,z,angle=env.LIMITS[task]
    keys=reg["parameters"]
    reg["registration"]=dict(physics=list(keys),radius_mm=xy,fields={},objects=OBJECTS[task],
        interpretation="XY and yaw are constant residuals on each recording's F0 poses. One Z moves the whole support surface. Units are mm and degrees. Complete all fields. A given world uses the same values on every recording.")
    fields=reg["registration"]["fields"]
    def add(k,target,unit,limit,binding):
        keys[k]=dict(object=target,unit=unit,lo=-limit,hi=limit,default=0.,origin="registration",
            locked=False,prior_id="P."+k,source="Static search envelope around registered overhead landmarks. Use matched FK, camera and load evidence to narrow it.",references=[])
        fields[k]=binding
    add("table_mm","station","mm",z,[-1,2])
    for i,name in enumerate(OBJECTS[task]):
        if scope is not None:
            from .evidence import related
            if not any(related("offset",name,dict(object=w["object"],stage=w["id"])) for w in scope):
                continue
        add(name+"_dx_mm",name,"mm",xy,[i,0])
        add(name+"_dy_mm",name,"mm",xy,[i,1])
        if angle:add(name+"_dyaw_deg",name,"deg",angle,[i,3])
    reg["assumptions"].append("Do not mistake a search envelope for a measured range. Reject changes unsupported by the observed contact geometry.")
    return reg


def decode(prior,base,m,reason):
    layout=deepcopy(base)
    for k,(idx,axis) in prior["registration"]["fields"].items():
        if idx>=0:layout[idx][axis]+=m[k]
    phys={k:m[k] for k in prior["registration"]["physics"]}
    c=dict(layout=layout,table_mm=m["table_mm"],model=phys,evidence=reason)
    return env.validate(prior["task"],None,c,base)


def geometry(task,ep,case,mod):
    """Use the same non-tunable FK as the live driver in the training-only geometric evidence."""
    if task==39:mod.setup()
    if task==17:mod.setup(ep)
    with (mod._modules() if task==5 else nullcontext()):
        from arm21 import forward,TRAVEL,fingers21
        q=strict.source(case["obs"])
        offsets=case['fixed'].get('offset')
        if offsets is None:offsets=load(mod.CORE/'world39.json')['offset']
        tips,frames=forward(q,offsets)
        pads=[np.vstack([points for points,_ in k]) for k in fingers21()]
        evidence={}
        for w in case["windows"]:
            side=int(w["arm"]=="right")
            a,b=w["start"],w["end"]
            ids=np.arange(a,b+1)
            if w.get('peak_frame') is not None: k=w["peak_frame"]
            else:
                widths=q[ids,7*side+6]
                k=int(ids[np.argmax(widths<=widths.min()+.005)])
            points=[]
            for j in range(2*side,2*side+2):
                mat=frames[k,j]
                p=(pads[j]@mat[:3,:3].T+mat[:3,3])*1000
                points.append(p[np.argmin(p[:,2])].round(3).tolist())
            evidence[w["id"]]=dict(frame=k,anchor="effort peak" if task==17 else "first near minimum opening",
                tcp_mm=(tips[k,side,:3,3]*1000).round(3).tolist(),
                axis=tips[k,side,:3,0].round(4).tolist(),nominal_opening_mm=round(float(q[k,side*7+6]*TRAVEL*2000),4),
                pad_low_mm=points)
        return evidence


def hints(case):
    return dict(registered_F0_xyz_mm_yaw_deg=case['reset_layout'],sweep=case["geometry_evidence"],
        note="The lowest hull vertex can be outside the target. Its height alone cannot prove touch.")


def validate_model(p,m):
    import math
    if "registration" not in p:return
    plan=p["registration"]
    for name in plan["objects"]:
        if name+"_dx_mm" not in m:continue
        if math.hypot(m[name+"_dx_mm"],m[name+"_dy_mm"])>plan["radius_mm"]+1e-7:
            raise ValueError("Radial shift exceeds registration bound for "+name)
