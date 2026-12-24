"""Registered v11 mug measurement with a mixed-surface inventory. Event rules remain identical."""
import hashlib
import numpy as np
from experiments.io import load,sha,plain
from experiments.protocols import base,rule
from v11 import environment
from v11.hang import _optical,_probes,DATA,SUB,STAGES,NAMES
from v14.geometry import fingers
from v14.cooking import audit_rays
from .geometry import mug_parts

def readout(out,par):
    from common import matrices
    from evaluate import minheight
    from threading05 import threading
    cfg=load(out/"config.json")
    if (cfg["params"]!=par or cfg["layout"]!=environment.layout(5,99,out) or cfg["adapter"]!=[] or
            cfg["mode"]!="measured" or cfg["episode_frames"]!=984 or cfg["extension"]!=0 or cfg["substeps"]!=SUB):
        raise ValueError("Unexpected motion, world, layout or clock")
    with np.load(DATA/"obs.npz",allow_pickle=False) as source:
        q=source["q"]
    with np.load(out/"states.npz",allow_pickle=False) as z,np.load(out/"substeps.npz",allow_pickle=False) as sub:
        p,imp,pts=sub["pose"],sub["imp"],sub["points"]
        u=z["commands"]
        n=983*SUB+1
        if (p.shape!=(n,7,7) or imp.shape!=(n,9,9) or pts.ndim!=2 or pts.shape[1]!=8 or
            q.shape!=(984,14) or not np.array_equal(z["q"],q) or not np.array_equal(u,q[1:]) or
            not np.isfinite(p).all() or not np.isfinite(imp).all() or not np.isfinite(pts).all() or
            np.any(imp<0) or not np.allclose(np.linalg.norm(p[:,:,3:],axis=2),1,rtol=0,atol=1e-5)
            or not np.array_equal(p[::SUB],z["pose"]) or not np.allclose(sub["t"],np.arange(len(p))/480.,rtol=0,atol=1e-7)):
            raise ValueError("Invalid 480 Hz trace or changed follower samples")
    opt=_optical(p[::SUB])
    probes=_probes(opt)
    geo=load(out/"geometry.json")
    masses=[par['rack_mass'],par['mug_mass'],par['mug_mass']]+[.034]*4
    cooked=load(out/"cooked.json")
    expected_hulls={f"D{i:02d}_"+tag for i in range(3) for tag,_,_ in mug_parts(i)}
    support=geo["supports"]
    rays=load(out/'finger-rays.json')
    logical=load(out/'logical-parts.json')
    parts=cfg['parts']
    if logical['physical']!=parts or len(parts)!=len(logical['logical']):raise ValueError('Contact inventory changed')
    index=parts.index([0,'base'])
    for k,(i,part) in enumerate(parts):
        if logical['logical'][k]!=(index if i==0 and part.startswith('base_') else k):
            raise ValueError('Incorrect base grouping')
    ok_geo=(geo["parts"]==len(cooked)==len(expected_hulls) and expected_hulls==set(cooked)==set(support)
            and all(len(cooked[name])==v[1]>=4 and 0<=v[2]<=.5 for name,v in support.items())
            and geo['raycast_sha256']==sha(out/'finger-rays.json') and len(rays)==4)
    for k,(v,t) in enumerate(fingers()):
        key,=[key for key in rays if key.startswith('/World/E000/D%02d/'%(k+3))]
        proj,contact,errors=audit_rays(v[t].astype(float)*1000.,rays[key],k%2)
        ok_geo=ok_geo and not errors and max(x['peak_mm'] for x in proj.values())<=.25
    spec=base("05-99")
    spec.update(frames=984,assets=[rule("registered_mass",True,gate=True),rule("cooked_shapes",True,gate=True)])
    v=dict(registered_mass=bool(np.allclose(np.array(geo["mass"]).reshape(-1),masses,atol=1e-7,rtol=0)),
           cooked_shapes=bool(ok_geo))
    events={}
    rot=matrices(p[:,:3])
    clear=np.array([minheight(p,rot,i) for i in range(3)]).T-environment.height(out)
    tilt=np.rad2deg(np.arccos(rot[:,:,2,2].clip(-1,1)))
    drift=np.linalg.norm(p[:,:3,:2]-p[:1,:3,:2],axis=2)*1000
    evidence="Task 05/99 annotated visual and gripper windows. Exact contact clock unavailable."
    def guard(key,x,limit,tol):
        spec["protection"].append(rule(key,limit,kind="max",tol=tol,require=True))
        v[key]=float(x)
    guard("rack_tilt_deg",tilt[245*SUB:983*SUB+1,0].max(),8.,8.)
    for i,stop in enumerate([109,390,650]):
        guard(NAMES[i]+"_initial_drift_mm",drift[:stop*SUB+1,i].max(),10.,10.)
        guard(NAMES[i]+"_initial_tilt_deg",tilt[:stop*SUB+1,i].max(),8.,8.)
    def test(name,tokens,matched,passed):
        start,end=next((a,b) for k,a,b,_ in STAGES if k==name)
        # Midpoints encode interval presence only, never a measured onset.
        center=(start+end)/2
        spec["stages"].append(dict(id=name,window=[start,end],tol_frames=0,
             source=evidence+" Midpoint labels encode presence only.",
             events=[[t,center] for t in tokens],response=[rule(name+"_valid",True,evidence,require=True)]))
        v[name+"_valid"]=bool(passed)
        events[name]=[[t,center] for t in matched]
    def interval(a,b):
        return slice((a-1)*SUB+1,b*SUB+1)
    def pinch(a,b):
        x=held[interval(a,b)]
        return x.reshape(-1,SUB).any(axis=1).all(),float(x.mean())
    diagnostics={}
    pairs=np.array([part[0] for part in cfg["parts"]])[pts[:,1:3].astype(int)]
    labels=np.array([part[1] for part in cfg["parts"]])[pts[:,1:3].astype(int)]
    rack_part=np.where(pairs[:,0]==0,labels[:,0],labels[:,1])
    other=np.where(pairs[:,0]==0,labels[:,1],labels[:,0])
    for i,(lo,hi,pad) in enumerate([(123,140,5),(426,440,3),(735,744,5)]):
        obj=NAMES[i]
        prefix=["rack","white","pink"][i]
        held=(imp[:,i,pad:pad+2]>1e-7).all(1)
        pad_any=(imp[:,i,3:7]>1e-7).any(1)
        contact=NAMES[i]+"_bilateral"
        key=prefix+"_grasp"
        good,ratio=pinch(lo,hi)
        test(key,[contact],[contact] if good else [],clear[hi*SUB,i]>10)
        probes.append(dict(id=prefix+"_pinch_fraction",stage=key,object=obj,kind="min",value=ratio,
            target=.85,tol=.15,unit="1",source=f"Simultaneous bilateral contact fraction over frames {lo}-{hi}",
            origin="guard",required=True))
        release=np.flatnonzero(pad_any)
        diagnostics[obj]=dict(bilateral_fraction=ratio,final_pad_frame=float(release[-1]/SUB) if len(release) else None,
                              max_lift_mm=float(clear[:,i].max()),end_xyz_mm=p[983*SUB,i,:3]*1000)
        if i==0:
            test("rack_approach",[],["unwanted"] if pad_any[:109*SUB+1].any() else [],drift[:109*SUB+1,0].max()<=10)
            ok,_=pinch(146,210)
            test("rack_carry",[contact],[contact] if ok else [],clear[180*SUB,0]>20 and clear[226*SUB,0]<=20)
            err=np.linalg.norm(p[345*SUB,0,:2]*1000-[588.,312.])
            placed=abs((opt["rack_yaw_345"]-190+180)%360-180)<=10 and err<=20
            test("rack_place",[],["rack_touch"] if pad_any[245*SUB:391*SUB].any() else [],placed)
            guard("rack_after_release_contacts",int(pad_any[245*SUB:].any()),0,1.)
            diagnostics[obj].update(center_error_mm=err,onset_observed=opt["sim"]["first_gt2"] is not None,
                disk_shift_real_px=opt["disk_reference_px"],
                disk_shift_sim_px=opt["disk_simulated_px"],yaw_real_deg=opt["real"]["turn_deg"],yaw_sim_deg=opt["sim"]["turn_deg"])
            continue
        a,b,through,since,peg=[(441,529,573,650,1),(745,843,897,949,5)][i-1]
        field=threading(p,i)
        inside=field["threaded"][:,peg-1]
        mask=(pairs.min(axis=1)==0)&(pairs.max(axis=1)==i)
        foot=np.zeros(len(p),bool)
        foot[pts[mask&(rack_part=="base"),0].astype(int)]=True
        hp=pts[mask&(rack_part==f"peg_{peg}")&np.char.startswith(other,"handle")]
        hits=np.zeros(len(p),bool)
        hits[hp[:,0].astype(int)]=True
        # Sleeping reports disappear. Require a handle contact since the latest peg entry.
        ix=np.arange(len(p))
        witness=np.maximum.accumulate(np.where(hits,ix,-1))>np.maximum.accumulate(np.where(~inside,ix,-1))
        supported=inside&witness&~foot&~(imp[:,i,3:]>1e-7).any(1)&(clear[:,i]>0)
        ok,ratio=pinch(a,b)
        test(prefix+"_carry",[contact],[contact] if ok else [],clear[interval(a,b),i].min()>10)
        t0,t1=((530,573) if i==1 else (844,912))
        ok,_=pinch(t0,t1)
        test(prefix+"_thread",[contact],[contact] if ok else [],
             inside[through*SUB:(through if i==1 else 907)*SUB+1].all() and clear[interval(t0,t1),i].min()>10)
        peg_name=f"{prefix}_handle_peg_{peg}"
        matching=[peg_name] if witness[since*SUB] and inside[since*SUB] else []
        if pad_any[since*SUB:983*SUB+1].any():
            matching.append("finger_after_release")
        stable=supported[since*SUB:983*SUB+1]
        test(prefix+"_release",[peg_name],matching,stable.all())
        spec["goal"].append(rule(prefix+"_suspended",True,"Assigned peg and free support through frame 983",require=True))
        v[prefix+"_suspended"]=bool(stable.all())
        guard(prefix+"_peg_penetration_mm",max(0.,-1000*hp[:,4].min()) if len(hp) else 0.,1.,1.)
        probes.append(dict(id=prefix+"_suspension_fraction",stage=prefix+"_release",object=obj,kind="min",
            value=stable.mean(),target=1.,tol=.05,unit="1",source="Correct aperture and handle witness without disk, pad or table support",
            origin="guard",required=True))
        diagnostics[obj].update(peg=peg,supported_fraction=stable.mean(),carry_pinch_fraction=ratio,
                                handle_first_frame=float(hp[0,0]/SUB) if len(hp) else None,
                                handle_impulse_Ns=hp[:,3].sum(),sustained_to_final_sample=bool(stable.all()))
    order={name:i for i,(name,*_) in enumerate(STAGES)}
    spec["stages"].sort(key=lambda row:order[row["id"]])
    diagnostics["white_mug"].update(real_span_px=opt["real"]["span_px"],sim_span_px=opt["sim"]["span_px"],
                                    peak_observed=opt["sim"]["peak_observed"])
    diagnostics["pink_mug"].update(real_rim_span_px=opt["pink_reference_px"],sim_rim_span_px=opt["pink_simulated_px"])
    return plain(dict(spec=spec,data=dict(case=spec["case"],events=events,values=v),probes=probes,
                      command_sha256=hashlib.sha256(np.ascontiguousarray(u,dtype="<f8").tobytes()).hexdigest(),
                      diagnostics=diagnostics))
