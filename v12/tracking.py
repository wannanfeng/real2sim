"""Full stage x object audit. Observe the solved state, never drive it.

All intervals are inclusive. A transition belongs to a frame when it ends in
that frame. A pose is the asset's reference frame, not necessarily its COM.
Angle deltas are geodesic distances on SO(3). World distances use mm.
"""
from collections import Counter
import numpy as np
from scipy.spatial.transform import Rotation

from experiments.io import load, plain
from v11 import registration
from .pose_sources import cameras
from . import video, witnesses


def names(task):
    return list(registration.OBJECTS[task]) + (["left_card","middle_card"] if task==17 else [])


def timeline(windows, frames):
    """Keep simultaneous actions. Audit approach, gaps and withdrawal too."""
    if len({w["id"] for w in windows})!=len(windows) or not windows:
        raise ValueError("Empty or ambiguous stage names")
    mask = np.zeros(frames,bool)
    for w in windows:
        if not 0<=w["start"]<=w["end"]<frames:
            raise ValueError("Out-of-clock interval")
        mask[w["start"]:w["end"]+1]=True
    edges = np.diff(np.r_[False,~mask,False].astype(int))
    gaps = [dict(id=f"observe_{a}_{b-1}",start=int(a),end=int(b-1),object=None)
            for a,b in zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1),strict=True)]
    out = sorted(windows+gaps,key=lambda w:(w["start"],w["end"]))
    if len(set(w["id"] for w in out))!=len(out):
        raise ValueError("Reserved interval ID collision")
    return out


def role(window, obj, windows):
    if obj==window["object"]:return "target"
    actions = [w for w in windows if w["object"]==obj]
    if any(w["end"]>=window["start"] and w["start"]<=window["end"] for w in actions):
        return "concurrent"
    if obj.endswith("_bin"):return "container"
    if any(w["end"]<window["start"] for w in actions):return "previous"
    return "pending" if actions else "bystander"


def groups(task):
    # Keep partner IDs stable. Include a button's cap and each watch's eight links.
    obj=names(task)
    ids=([0,1,2,10,11] if task==17 else list(range(len(obj))))
    bodies={n:[i] for n,i in zip(obj,ids,strict=True)}
    if task==17:
        for i in range(3): bodies[obj[i]].append(3+i)
    if task==39:
        for i in range(3): bodies[obj[i+5]].extend(range(15+i*8,23+i*8))
    first={5:3,17:6,39:11}[task]
    for j,k in enumerate(("left_0","left_1","right_0","right_1")):
        bodies[k]=[first+j]
    count={5:7,17:12,39:39}[task]
    bodies.update(table=[count],robot_shell=[count+1])
    if sorted(sum(bodies.values(),[]))!=list(range(count+2)):
        raise ValueError("Incomplete contact map")
    return bodies


def traces(task,run,n):
    with np.load(run/"substeps.npz",allow_pickle=False) as f:
        p=f["pose"].astype(float)
        time=f["t"].astype(float)
        if task!=39:imp=f["imp"]
    sub=16 if task==5 else 8
    if len(p)!=1+(n-1)*sub or time.shape!=(len(p),) or not np.allclose(
            time,np.arange(len(p))/(30*sub),rtol=0,atol=1e-5):
        raise ValueError("Object clock mismatch")
    if not np.isfinite(p).all() or not np.allclose(np.linalg.norm(p[:,:,3:],axis=2),1,atol=.0001):
        raise ValueError("Malformed object pose")
    with np.load(run/"states.npz",allow_pickle=False) as a:
        if not np.array_equal(p[::sub],a["pose"]):
            raise ValueError("Object frame and substep mismatch")
    if task==39:
        with np.load(run/"hits.npz",allow_pickle=False) as f:imp=f["imp"]
    count=p.shape[1]+2
    if imp.shape!=(n if task==39 else len(p),count,count) or not np.isfinite(imp).all() or (imp<0).any():
        raise ValueError("Incomplete impulses")
    return p,sub,imp


def motion(p,k0,k1,rate):
    """Include the transition over a window boundary in both the peak and path."""
    xyz=p[k0:k1+1,:3]*1000
    q=p[k0:k1+1,3:]
    q=q/np.linalg.norm(q,axis=1)[:,None]
    d=np.linalg.norm(xyz-xyz[0],axis=1)
    rot=np.rad2deg(2*np.arccos(np.clip(abs(q@q[0]),0,1)))
    tilt=np.rad2deg(np.arccos(np.clip(1-2*(q[:,0]**2+q[:,1]**2),-1,1)))
    dz=xyz[:,2]-xyz[0,2]
    increments=np.linalg.norm(np.diff(xyz,axis=0),axis=1)
    return dict(origin_start_mm=xyz[0].round(3),origin_end_mm=xyz[-1].round(3),
                delta_mm=(xyz[-1]-xyz[0]).round(3),path_mm=round(float(increments.sum()),3),
                max_excursion_mm=round(float(d.max()),3),peak_frame=(k0+int(d.argmax()))/rate,
                max_origin_rise_mm=round(float(dz.max()),3),min_origin_rise_mm=round(float(dz.min()),3),
                max_rotation_deg=round(float(rot.max()),3),peak_rotation_frame=(k0+int(rot.argmax()))/rate,
                end_tilt_deg=round(float(tilt[-1]),3),peak_tilt_deg=round(float(tilt.max()),3),
                peak_origin_speed_mm_s=round(float(increments.max(initial=0)*rate*30),3))


def severity(values):
    v=set(values)
    if not v or not v<={"fail","pass","unknown"}:raise ValueError("Missing or invalid gate state")
    return "fail" if "fail" in v else "unknown" if "unknown" in v else "pass"


def evaluate(task,ep,env,run,case,visual,interaction):
    objs=names(task)
    n=visual["real_frames"]
    if visual["task"]!=task or visual["episode"]!=ep or len(visual["tracks"])!=len(objs):
        raise ValueError("Recording and object ledger differ")
    p,sub,imp=traces(task,run,n)
    rate=1 if task==39 else sub
    clock=np.arange(n)*sub
    cam=cameras(task,ep)["overhead"]
    bodies=groups(task)
    windows=case["windows"]
    event={(x["stage"],x["object"]):x for x in interaction["rows"]}
    expected={(w["id"],w["object"]) for w in windows}
    if set(event)!=expected or len(event)!=len(interaction["rows"]):
        raise ValueError("Incomplete target interaction coverage")
    stages=timeline(windows,n)
    anchors=witnesses.check(task,ep,run,cam,p,sub)
    rows=[]
    for i,name in enumerate(objs):
        track=visual["tracks"][i]
        members=bodies[name]
        state=p[:,members[0]]
        landmarks=1000*state[:,:3]+Rotation.from_quat(state[:,3:]).apply([0,0,track["landmark_z_mm"]])
        impacts=imp[:,members,:].sum(axis=1)
        signals={other:impacts[:,indices].sum(axis=1) for other,indices in bodies.items() if other!=name}
        for w in stages:
            a,b=w["start"],w["end"]
            k0,k1=max(0,a-1)*sub,b*sub
            info=motion(state,k0,k1,sub)
            label=role(w,name,windows)
            partners={}
            for peer,load_n in signals.items():
                first=max(0,(a-1)*rate+1)
                seg=load_n[first:b*rate+1]
                idx=np.flatnonzero(seg>1e-6)
                if len(idx):
                    partners[peer]=dict(first_frame=(first+int(idx[0]))/rate,
                        last_frame=(first+int(idx[-1]))/rate,active_samples=len(idx),
                        impulse_Ns=round(float(seg.sum()),7))
            info.update(contacts=partners,contact_hz=rate*30)
            if task==17 and i<3:
                cap=p[k0:k1+1,members[1],:3]-state[k0:k1+1,:3]
                z=Rotation.from_quat(state[k0:k1+1,3:]).inv().apply(cap)[:,2]*1000
                info["cap_travel_span_mm"]=round(float(np.ptp(z)),4)
            if task==39 and len(members)>1:
                links=p[k0:k1+1,members[1:],:3]
                info["max_link_displacement_mm"]=round(float(np.linalg.norm(links-links[0],axis=2).max()*1000),3)
            # A pre-grasp check ends at the first interaction. Do not compare a
            # released object to its initial location after an intentional move.
            static=(task==17 or label in ("pending","bystander","container"))
            if task==5 and name=="rack" and w["id"]=="rack_approach":static=True
            checks=[t for t in anchors.get(name,[]) if a-1<t["frame"]<=b]
            if label=="previous" and not static:
                for post in visual.get("placements",[]):
                    if post["object"]!=name or post["reference"]>b or post["end"]<a:continue
                    z=post["landmark_z_mm"]
                    world=1000*state[:,:3]+Rotation.from_quat(state[:,3:]).apply([0,0,z])
                    measured=video.residual(cam,post,world,clock,a,b)
                    info.setdefault("post_placement",[]).append(measured)
                    if measured["status"]!="unknown" or not checks:
                        checks.append(dict(test="post-placement position and drift",status=measured["status"],
                                           frame=measured.get("frame",a)))
            if static:
                rms=video.residual(cam,track,landmarks,clock,a,b)
                info["image_displacement"]=rms
                # Occlusion does not certify immobility. A separately registered
                # observation can still test this window when a feature is absent.
                if rms["status"]!="unknown" or (not checks and label!="target"):
                    checks.append(dict(test="overhead displacement",status=rms["status"],frame=rms.get("frame",a)))
                if label!="container":
                    drift=np.linalg.norm(state[k0:k1+1,:3]-state[0,:3],axis=1)*1000
                    limit=3 if task==17 else 8
                    info.update(max_drift_from_F0_mm=round(float(drift.max()),3),guard_mm=limit)
                    if drift.max()>limit:
                        checks.append(dict(test="unexpected motion before manipulation",status="fail",
                                           frame=(k0+int(np.flatnonzero(drift>limit)[0]))/sub))
            related=[(w["id"],name)] if label=="target" else []
            if label=="concurrent":
                related=[(x["id"],name) for x in windows if x["object"]==name and x["start"]<=b and x["end"]>=a]
            for key in related:
                e=event[key]
                # Only transfer a complete interaction verdict to its own row.
                if label=="target":
                    checks.append(dict(test="interaction",status=e["status"],frame=e.get("frame",e["start"]),reference=e["stage"]))
                else:info.setdefault("overlapping_actions",[]).append(e["stage"])
            # The other hand may still be moving. An event outside this
            # interval cannot determine the status of this particular cell.
            if label=="concurrent":
                for key in related:
                    e=event[key]
                    f=e.get("frame",e["start"])
                    if a<=e["start"]<=e["end"]<=b:
                        checks.append(dict(test="concurrent event",status=e["status"],frame=f))
            if not checks:
                checks=[dict(test="no independent witness for this interval",frame=a,status="unknown")]
            result=severity([x["status"] for x in checks])
            why=min((x for x in checks if x["status"]==result),key=lambda t:t["frame"])
            info.update(checks=checks)
            rows.append(dict(stage=w["id"],object=name,role=label,start=a,end=b,status=result,
                             frame=why["frame"],reason=why["test"],metrics=info,
                             source="Pinned overhead RGB, task annotations and solver substeps. See the individual checks."))
    rows.sort(key=lambda r:(r["start"],r["end"],objs.index(r["object"])))
    expected={(w["id"],name) for w in stages for name in objs}
    if {(r["stage"],r["object"]) for r in rows}!=expected or len(rows)!=len(expected):
        raise ValueError("Incomplete stage x object coverage")
    return plain(dict(status=severity([r["status"] for r in rows]),rows=rows,counts=dict(Counter(r["status"] for r in rows)),
        objects=objs,stages=stages,expected=len(expected),state_hz=30*sub,
        note="Origin rises include rotation. Only the interaction check tests support clearance. No unseen real poses are assigned."))
