"""Object histories and interaction dependencies over one continuous replay.

Every event refers to one immutable object record. The graph reads all body
states from the solver, including idle intervals. Image and load witnesses
are limited to their actual time ranges. A contact chain can explain a
disturbance, but time order alone cannot establish a physical cause.
"""
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from experiments.io import digest, load, plain, sha
from v12 import tracking
from . import graph_contacts as contacts

VERSION="Object history 1"


def _params(task,i,env):
    # The mass and friction of the individual body are separately read from
    # the actual construction. Here list shared parameter ownership.
    if task==17:prefix=("",) if i<3 else ()
    elif task==5:prefix=("rack_",) if i==0 else ("mug_",)
    else:prefix=("digital_",) if i==5 else ("analog_",) if i in (6,7) else ()
    return {k:v for k,v in env["model"].items() if k.startswith(prefix)}


def _flex(state,ids):
    """Two chains of five and three links. Each starts at the watch housing."""
    links=state[:,ids]
    span=1000*np.linalg.norm(links[:,5,:3]-links[:,8,:3],axis=1)
    parent=links[:,[0,1,2,3,4,0,6,7],3:]
    child=links[:,1:,3:]
    angle=np.rad2deg(2*np.arccos(np.clip(abs(np.sum(parent*child,axis=2))/(
        np.linalg.norm(parent,axis=2)*np.linalg.norm(child,axis=2)),0,1)))
    return span,angle


def _history(p,sub,ids,task,rows):
    origin=p[:,ids[0]]
    motion=Rotation.from_quat(origin[:,3:])
    auxiliary=None
    if task==39 and len(ids)==9:
        auxiliary=_flex(p,ids)
    if task==17 and len(ids)==2:
        auxiliary=1000*motion.inv().apply(p[:,ids[1],:3]-origin[:,:3])[:,2]
    def state(k):
        r=dict(frame=k/sub,xyz_mm=(origin[k,:3]*1000).round(5),xyzw=origin[k,3:].round(7))
        if task==17 and auxiliary is not None:
            r["cap_height_in_base_mm"]=round(float(auxiliary[k]),5)
        if task==39 and auxiliary is not None:
            r["end_link_span_mm"]=round(float(auxiliary[0][k]),4)
            r["link_relative_angles_deg"]=auxiliary[1][k].round(3)
        return r
    history=[]
    for row in rows:
        a,b=max(row["start"]-1,0)*sub,row["end"]*sub
        m=row["metrics"]
        item=dict(stage=row["stage"],role=row["role"],before=state(a),after=state(b),
                  status=row["status"],reason=row["reason"],checks=m["checks"],
                  delta_mm=m["delta_mm"],max_excursion_mm=m["max_excursion_mm"],
                  peak_frame=m["peak_frame"],max_rotation_deg=m["max_rotation_deg"],
                  peak_rotation_frame=m["peak_rotation_frame"],partners=sorted(m["contacts"]))
        if task==39 and auxiliary is not None:
            span,angle=auxiliary
            segment=span[a:b+1]
            item["flex"]=dict(min_span_mm=segment.min(),max_span_mm=segment.max(),
                shortest_frame=(a+segment.argmin())/sub,
                link_angle_range_deg=np.ptp(angle[a:b+1],axis=0).round(3))
        if task==17 and auxiliary is not None:
            item["cap_travel_span_mm"]=float(np.ptp(auxiliary[a:b+1]))
        history.append(item)
    return history


def _phases(task,row):
    """Reference windows and observable outcomes, separate from inferred causes."""
    m=row["metrics"]
    a,b=row["start"],row["end"]
    failed=row.get("failed_checks",[])
    phases=[]
    def add(key,window,expect,seen,errors,available):
        if window is None:window=[a,b]
        lo,hi=window
        if not a<=lo<=hi<=b:raise ValueError("Event phase outside registered window")
        status="unknown" if row["status"]=="unknown" or not available else "fail" if errors else "pass"
        phases.append(dict(id=key,start=lo,end=hi,expected=expect,observed=seen,
                           status=status,failed_checks=errors))
    if row["status"]=="unknown":
        add("unresolved",None,"inspect the recorded event",{},[],False)
        return phases
    if task==39:
        miss=m["expected"]=="failed"
        c=m["acquisition"]
        acquire=c.get("first_touch_frame" if miss else "first_dual_frame")
        add("close",c["window"],"attempt with contact" if miss else "bilateral "+c["target_part"],
            dict(first_touch=c["first_touch_frame"],first_dual=c["first_dual_frame"],part=c["target_part"]),
            [v for v in failed if v.startswith("close:")],acquire is not None or bool(failed))
        carry=m["carry"]
        add("carry",carry.get("window"),"no sustained transport" if miss else "supported transport",
            {k:carry[k] for k in ("peak_clearance_mm","dual_fraction","first_supported_lift_frame",
                     "relative_p95_mm","opposed_fraction","last_dual_frame","longest_dual_ms") if k in carry},
            [v for v in failed if v.startswith("carry:")],"peak_clearance_mm" in carry)
        rel=m["release"]
        # Last-third-second retention is distinct from immediate release.
        settled=[v for v in failed if "target bin" in v or "table height" in v]
        release_errors=[v for v in failed if v.startswith("release:") and v not in settled]
        add("release",rel["window"],"withdraw" if miss else "release from grip",
            {k:rel[k] for k in ("target_bin","last_touch_frame","last_dual_frame",
                                  "opening_frame_plus_1mm") if k in rel},
            release_errors,bool(release_errors or acquire is not None))
        if not miss:
            add("settle",[rel["window"][1],b],rel["support"],
                {k:rel[k] for k in ("target_bin","end_clearance_mm",
                                   "inside_at_window_end","retained_last_third_second") if k in rel},
                settled,"end_clearance_mm" in rel)
    elif task==17:
        add("press",None,"one trigger with the recorded arm near the effort peak",
            dict(contact=m["first_contact_frame"],triggers=m["trigger_frames"],
                 peak_travel_mm=m["peak_travel_mm"],effort_peak=m["peak_effort_frame"]),
            [v for v in failed if "reset" not in v],True)
        add("release",None,"one reset after the trigger",
            dict(releases=m["release_frames"],end_travel_mm=m["end_travel_mm"]),
            [v for v in failed if "reset" in v or "outside registered" in v],
            bool(m["trigger_frames"] or m["release_frames"] or failed))
    else:
        phase=row["stage"].split("_",1)[1]
        if phase=="grasp":
            c=m["acquisition"]
            # Use concrete subchecks. Failure to carry does not erase first contact.
            errors=[e for e in failed if "closure" in e or "acquisition" in e or "opening" in e]
            add("close",c["window"],"bilateral "+c["target_part"],
                dict(first_touch=c["first_touch_frame"],first_dual=c["first_dual_frame"]),errors,True)
            add("lift",m["hold"]["window"],"rise with bilateral support",
                dict(dual_fraction=m["hold"]["dual_fraction"],last_dual=m["hold"]["last_dual_frame"],
                     clearance_mm=m["clearance_at_anchor_mm"]),[e for e in failed if e not in errors],True)
        elif phase in ("place","release"):
            settled=[e for e in failed if "overhead anchor" in e or "independently suspended" in e]
            add("release",m["window"],"withdraw from grip",
                dict(last_touch=m["last_touch_frame"],last_dual=m["last_dual_frame"]),
                [e for e in failed if e not in settled],True)
            add("settle",[m["window"][1],b],
                "placed on worktop" if phase=="place" else "independent support by assigned peg",
                {k:m[k] for k in ("reference_frame","assigned_peg","fraction_supported","support_from_frame",
                                "center_error_mm","yaw_error_deg") if k in m},settled,True)
        else:
            expected={"approach":"no premature contact","carry":"transport under load",
                      "thread":"handle on assigned peg","place":"rack on table at observed pose",
                      "release":"independent support by assigned peg"}[phase]
            add(phase,None,expected,{k:v for k,v in m.items() if k in (
                "first_unexpected_touch_frame","dual_fraction","peak_clearance_mm",
                "inside_fraction","assigned_peg","center_error_mm","yaw_error_deg",
                "fraction_supported","last_touch_frame","last_dual_frame")},failed,True)
    if any(p["status"]=="fail" for p in phases)!=(row["status"]=="fail"):
        raise ValueError("Unrepresented interaction failure")
    return phases


def _event(task,row,adj):
    a,b,name=row["start"],row["end"],row["object"]
    edges=[e for e in adj[name] if contacts.overlap(e,a,b)]
    peer=lambda e:contacts.peer(e,name)
    held=[e for e in edges if peer(e) in (row["arm"]+"_0",row["arm"]+"_1")]
    parts=_phases(task,row)
    expected=row["metrics"].get("expected",parts[0]["expected"])
    return dict(stage=row["stage"],object=name,arm=row["arm"],start=a,end=b,
                frame=row["frame"],expected=expected,phases=parts,status=row["status"],
                source=row["source"],reason=row["reason"],
                observed=dict(contacts=[e["id"] for e in edges],active_pad_contacts=[e["id"] for e in held],
                              partners=sorted(set(peer(e) for e in edges)),
                              checked_phases=[p["id"] for p in parts if p["status"]!="unknown"]))


def _anchor(row,outcome,adj):
    frame=row.get("frame",row["start"])
    reason=row["reason"]
    if outcome:
        reason=outcome["reason"]
        frame=outcome["frame"]
    edges=[e for e in adj[row["object"]] if contacts.overlap(e,row["start"],row["end"])]
    return dict(stage=row["stage"],object=row["object"],frame=frame,status=row["status"],
                reason=reason,role=row["role"],partners=sorted({contacts.peer(e,row["object"]) for e in edges}),
                interval=[row["start"],row["end"]],time_basis="observation interval or check anchor")


def _validate(task,ep,env,review,visual):
    if task!=review["task"] or ep!=review["episode"] or digest(env)!=review["environment"]:
        raise ValueError("Different environment or observation")
    if visual is not None and (visual["task"]!=task or visual["episode"]!=ep or digest(visual)!=review["visual"]):
        raise ValueError("Different visual evidence")
    tracking_data=review["gates"]["tracking"]
    if tracking_data["objects"]!=tracking.names(task):
        raise ValueError("Incomplete object registry")
    stages=tracking_data["stages"]
    windows=[w for w in stages if w["object"] is not None]
    frames=1+max(w["end"] for w in stages)
    if stages!=tracking.timeline(windows,frames) or (visual is not None and visual["real_frames"]!=frames):
        raise ValueError("Missing or mistimed transition")
    expected={(w["id"],w["object"],w["start"],w["end"]) for w in windows}
    events=review["gates"]["interaction"]["rows"]
    rows=tracking_data["rows"]
    cells={(w["id"],n,w["start"],w["end"]) for w in stages for n in tracking_data["objects"]}
    for seq,keys in [(events,expected),(rows,cells)]:
        if {(x["stage"],x["object"],x["start"],x["end"]) for x in seq}!=keys or len(seq)!=len(keys):
            raise ValueError("Missing object or interaction window")
    return stages,frames


def evaluate(task,ep,env,run,review,visual=None):
    """Link every repeated trial of an object to the same model and its solved trajectory."""
    run=Path(run)
    stages,n=_validate(task,ep,env,review,visual)
    p,sub,imp=tracking.traces(task,run,n)
    edges=contacts.extract(task,run,imp,sub)
    adj=contacts.incident(edges)
    aliases=tracking.groups(task)
    events=[_event(task,r,adj) for r in review["gates"]["interaction"]["rows"]]
    target={e["stage"]:e for e in events}
    matrix=review["gates"]["tracking"]["rows"]
    rmap={(r["stage"],r["object"]):r for r in matrix}
    assets={r["object"]:r for r in review["gates"]["collision"]["rows"]}
    registry={}
    protected=set()
    for i,name in enumerate(tracking.names(task)):
        model=assets.get(name,{}).get("metrics",{})
        props=dict(initial=env["layout"][i],table_mm=env["table_mm"],parameters=_params(task,i,env),
                   construction=(load(run/"construction.json") if (run/"construction.json").exists()
                       else load(run/"build-receipt.json")["settings"] if (run/"build-receipt.json").exists() else {}),
                   geometry_sha256=model.get("source",{}).get("geometry_sha256"),
                   mass_kg=model.get("mass_kg"),static_mu=model.get("static_mu"),members=aliases[name])
        owned=[e for e in events if e["object"]==name]
        for j,e in enumerate(owned):
            e.update(attempt=1 if task==5 else j+1,sequence=j+1,previous=owned[j-1]["stage"] if j else None,
                     model_sha256=digest(props))
            if e["status"]=="pass":protected.add("event/"+name+"/"+e["stage"])
            for phase in e["phases"]:
                if phase["status"]=="pass":
                    protected.add("phase/"+name+"/"+e["stage"]+"/"+phase["id"])
        rows=[rmap[w["id"],name] for w in stages]
        history=_history(p,sub,aliases[name],task,rows)
        for r,h in zip(rows,history,strict=True):
            if not np.allclose(h["before"]["xyz_mm"],r["metrics"]["origin_start_mm"],atol=.00051,rtol=0) or not np.allclose(
                    h["after"]["xyz_mm"],r["metrics"]["origin_end_mm"],atol=.00051,rtol=0):
                raise ValueError("Stage boundary position disagrees with solved states")
            base="observation/"+name+"/"+r["stage"]
            if r["status"]=="pass":protected.add(base)
            for ix,c in enumerate(h["checks"]):
                if c["status"]=="pass":
                    # A pose anchor has a fixed source frame. For video residuals
                    # the worst sample moves with the candidate. Do not key by it.
                    suffix=str(c["frame"]) if "range" in c else ""
                    protected.add("/".join((base,c["test"],suffix)))
        registry[name]=dict(model=props,model_sha256=digest(props),history=history,
            status=tracking.severity([r["status"] for r in rows]+[e["status"] for e in owned]),
            actions=[e["stage"] for e in owned],edge_ids=[e["id"] for e in adj[name]])
    records=[]
    issues=[]
    for w in stages:
        actions=target.get(w["id"])
        section=[]
        for name in registry:
            r=rmap[w["id"],name]
            section.append(r["status"])
            if r["status"]!="pass":
                owned=actions if r["reason"]=="interaction" and r["role"]=="target" else None
                issues.append(_anchor(r,owned,adj))
        if actions:
            section.append(actions["status"])
            if actions["status"]=="fail" and rmap[w["id"],actions["object"]]["reason"]!="interaction":
                carrier=dict(rmap[w["id"],actions["object"]],status="fail")
                issues.append(_anchor(carrier,actions,adj))
        records.append(dict(id=w["id"],start=w["start"],end=w["end"],object=w["object"],
                            status=tracking.severity(section),counts=dict(Counter(section[:len(registry)])),
                            overlapping=[x["id"] for x in stages if x!=w and w["start"]<=x["end"] and w["end"]>=x["start"]]))
    issues.sort(key=lambda r:(r["frame"],r["status"]!="fail",r["object"],r["stage"]))
    first=next(iter(issues),None)
    failures=[i for i in issues if i["status"]=="fail"]
    gaps=[i for i in issues if i["status"]=="unknown"]
    return plain(dict(version=VERSION,task=task,episode=ep,status=tracking.severity([s["status"] for s in records]),
        objects=registry,stages=records,events=events,edges=edges,chains=contacts.chains(edges),
        protected=sorted(protected),first_blocker=first,first_failure=next(iter(failures),None),
        coverage_gaps=gaps,frames=n,hz=sub*30,trajectory_sha256=sha(run/"substeps.npz"),
        visual_sha256=review["visual"],environment_sha256=review["environment"],
        note="Impulse edges are solver witnesses only. Part rows list member IDs and integrated Ns. "
             "An absent edge is absence of a reported impulse. Motion and support checks retain source uncertainty."))


def regressions(before,after):
    """Preserve phase and object witnesses even inside a previously failed stage."""
    for field in ("version","task","episode","frames","visual_sha256"):
        if before[field]!=after[field]:raise ValueError("Cannot compare distinct evidence")
    if set(before["objects"])!=set(after["objects"]):
        raise ValueError("Changed object inventory")
    key=lambda graph:[(s["id"],s["object"],s["start"],s["end"]) for s in graph["stages"]]
    if key(before)!=key(after):raise ValueError("Changed time windows")
    return sorted(set(before["protected"])-set(after["protected"]))


def invalidate(before,changed_objects):
    """Return a conservative dependency neighborhood for diagnosis.

    Even an unseen edge may appear under a different reset, so every change
    requires a full restart, including when no old inter-object links exist.
    """
    nodes=set(before["objects"])
    changed=set(changed_objects)
    if not changed:raise ValueError("Provide at least one changed object")
    if not changed<=nodes:
        if not changed<=(nodes|set(contacts.BOUNDARY)|{"station","solver","calibration"}):
            raise ValueError("Unknown object")
        changed=nodes
    reached={k:0 for k in changed}
    pairs=[e for e in before["edges"] if e["kind"]=="between_objects"]
    for _ in range(len(nodes)):
        previous=reached.copy()
        for r in pairs:
            for a,b in ((r["a"],r["b"]),(r["b"],r["a"])):
                if a in reached and reached[a]<=r["end"]:
                    reached[b]=min(reached.get(b,np.inf),max(reached[a],r["start"]))
        if previous==reached:break
    return dict(affected_objects=sorted(reached),first_possible_effect=reached,restart_frame=0,
                stages=[s["id"] for s in before["stages"]],full_replay=True)

