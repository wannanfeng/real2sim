"""Conjunctive review, with actionable evidence kept apart from the CRF scale."""
from collections import Counter
from math import fsum, isfinite
from threading import RLock

from experiments.io import digest, plain
from v11 import environment
from . import assets, interaction, pose, tracking

ORDER=("initial","inventory","settled","collision","interaction","tracking")
RULES=dict(version="Scene and interaction review 1", order=ORDER,
    acceptance="Pass recorded-motion verification and CRF-v3.1 plus every required scene and event check.",
    diagnostic="Failed and unresolved trials may be simulated for diagnosis. They cannot be accepted.",
    search="Use earliest incomplete prerequisite and improve that one before a downstream event. Retain prior successes.",
    exclusions="No pose injection, trajectory corrections, geometry enlargement or fitting to held-out outcomes.")
# The SDK legacy adapters isolate modules by manipulating interpreter imports.
# Protect the CPU inspection step across lanes, without serializing PhysX workers.
LOCAL=RLock()


def before(task,ep,env):
    environment.validate(task,ep,env)
    with LOCAL:
        initial=pose.evaluate(task,ep,env)
        inventory=assets.evaluate(task,ep,env)
    return plain(dict(task=task,episode=ep,environment=digest(env),initial=initial,inventory=inventory,
                      mode="candidate" if initial["status"]==inventory["status"]=="pass" else "diagnostic"))


def inspect(task,ep,env,run,case,visual,pre):
    if (task,ep,digest(env))!=(pre["task"],pre["episode"],pre["environment"]):
        raise ValueError("Preflight bound to a different environment")
    with LOCAL:
        settled=pose.evaluate(task,ep,env,run)
        collision=assets.evaluate(task,ep,env,run)
        actions=interaction.evaluate(task,ep,env,run)
        matrix=tracking.evaluate(task,ep,env,run,case,visual,actions)
    gates=dict(initial=pre["initial"],inventory=pre["inventory"],settled=settled,
               collision=collision,interaction=actions,tracking=matrix)
    validate(task,case,gates,visual["real_frames"])
    return plain(dict(task=task,episode=ep,environment=digest(env),visual=digest(visual),
                      gates=gates,summary=summarize(gates)))


def validate(task,case,gates,n):
    if set(gates)!=set(ORDER):raise ValueError("Missing review section")
    names=set(tracking.names(task))
    events={(w["id"],w["object"],w["start"],w["end"]) for w in case["windows"]}
    matrix={(w["id"],name,w["start"],w["end"]) for w in tracking.timeline(case["windows"],n) for name in names}
    for key,data in gates.items():
        rows=data["rows"]
        if any(not r.get("source") or not r.get("reason") or not isinstance(r.get("metrics"),dict) for r in rows):
            raise ValueError("Unattributed observation")
        if tracking.severity([r["status"] for r in rows])!=data["status"]:
            raise ValueError("Inconsistent review status "+key)
        if key in ("tracking","interaction"):
            expected=matrix if key=="tracking" else events
            if {(r["stage"],r["object"],r["start"],r["end"]) for r in rows}!=expected or len(rows)!=len(expected):
                raise ValueError("Missing, duplicated or displaced row in "+key)
        elif data["status"]=="pass":
            found=[r["object"] for r in rows]
            if key in ("inventory","collision"):
                required=names|{"left_finger_0","left_finger_1","right_finger_0","right_finger_1","table"}
            else:required=names
            if not required<=set(found) or len(set(found))!=len(found):
                raise ValueError("Incomplete object inventory in "+key)


def issue(row,key):
    v=dict(section=key,object=row["object"],reason=row["reason"],status=row["status"])
    for k in ("stage","role","frame","start","end"):
        if k in row:v[k]=row[k]
    return v


def summarize(gates):
    states={k:gates[k]["status"] for k in ORDER}
    counts={k:dict(Counter(r["status"] for r in gates[k]["rows"])) for k in ORDER}
    def pending(keys):
        return [issue(r,k) for k in keys for r in gates[k]["rows"] if r["status"]!="pass"]
    def when(r):
        return r.get("frame",r.get("start",0)),r["status"]!="fail"
    static=pending(ORDER[:4])
    dynamic=sorted(pending(ORDER[4:]),key=when)
    first=next(iter(static+dynamic),None)
    flags=[r for r in dynamic if r["status"]=="fail"]
    # Rank hypotheses by how far they got through prerequisites, then continuous
    # reprojection residuals. A total CRF can never buy a failed earlier gate.
    level=next((i for i,k in enumerate(ORDER) if states[k]!="pass"),len(ORDER))
    errors=[]
    for key in ("initial","settled"):
        for r in gates[key]["rows"]:
            m=r["metrics"]
            errors.extend(float(m[k])/v for k,v in m.get("limits",{}).items() if k in m and v>0)
    if not all(isfinite(x) and x>=0 for x in errors):raise ValueError("Nonfinite registration error")
    prefix=0
    for r in sorted(gates["interaction"]["rows"],key=lambda r:r["start"]):
        if r["status"]!="pass":break
        prefix+=1
    return dict(status=tracking.severity(states.values()),sections=states,counts=counts,
                passed_prerequisites=level,registration_loss=(fsum(x*x for x in errors)/len(errors))**.5 if errors else None,
                passed_event_prefix=prefix,first_blocker=first,first_observed_event_failure=next(iter(flags),None),
                coverage_blockers=[x for x in dynamic if x["status"]=="unknown"],
                protected=[key+"/"+r.get("stage","reset")+"/"+r["object"]
                           for key in ORDER for r in gates[key]["rows"] if r["status"]=="pass"],
                unresolved_rows=sum(n.get("unknown",0) for n in counts.values()),
                repair=repair(first,gates))


def repair(first,gates):
    if first is None:return "Keep all observed anchors. Inspect CRF and the original physical gates before promotion."
    k=first["section"]
    if k in ("initial","settled"):
        cal=gates[k].get("calibration",{})
        if cal.get("status")!="pass":
            return "Resolve inter-camera and support-plane disagreement. Recalibrate from independent landmarks. Do not convert conflicting pixels directly to a pose offset."
        return "Re-register F0 from camera landmarks. Recheck support and settling before fitting physical coefficients."
    if k in ("inventory","collision"):
        return "Recheck the official source, units, effective hulls, gaps, filters and mobility. Rebuild the adapter from source before any dynamics fit."
    if first["status"]=="unknown":
        return "Acquire an independent observation for the listed object and interval. Keep occluded states unresolved."
    if k=="interaction":
        return "Find the first mismatched contact, clearance or release. Check both pad surfaces and the support chain before proposing a response parameter."
    return "Inspect the first displaced object and its contact partners. Protect previously placed objects and retest the earlier stages."


def apply(base,summary):
    if not summary or set(summary["sections"])!=set(ORDER):
        raise ValueError("Incomplete acceptance decision")
    accepted=base["accepted"] and base["strict_verified"] and summary["status"]=="pass" and all(
             x=="pass" for x in summary["sections"].values())
    rejected=["scene."+k+"."+v for k,v in summary["sections"].items() if v!="pass"]
    return dict(base,quality=summary,crf_only_accepted=base["accepted"],accepted=bool(accepted),
                failed=list(base["failed"])+rejected,
                status="invalid" if base["status"]=="invalid" else ("pass" if accepted else "provisional"))


def feedback(review):
    """A small authorized view for the next calibration turn. No test rows."""
    gates=review["gates"]
    out={k:v for k,v in review["summary"].items() if k not in ("protected","coverage_blockers")}
    out["coverage_blockers"]=review["summary"]["coverage_blockers"][:3]
    out["calibration"]=gates["initial"].get("calibration",{})
    out["observations"]=[]
    for k in ("initial","settled","collision","interaction","tracking"):
        issues=[x for x in gates[k]["rows"] if x["status"]!="pass"]
        if k=="tracking":issues.sort(key=lambda r:(r["status"]!="fail",r.get("frame",r["start"])))
        for r in issues[:4 if k in ("tracking","interaction","collision") else 12]:
            item=issue(r,k)
            m=r["metrics"]
            item["measurement"]={s:m[s] for s in ("residual_xy_mm","residual_px","wrist_px","yaw_error_deg",
                "settle_xy_mm","overhead_px","max_excursion_mm","max_rotation_deg","delta_mm","image_displacement",
                "cooked_max_mm","worst_hull","max_stroke_mm") if s in m}
            if k=="interaction":
                for phase in ("acquisition","hold","carry","release"):
                    if phase in m:
                        item["measurement"][phase]={f:v for f,v in m[phase].items() if f in (
                            "window","first_dual_frame","last_dual_frame","peak_clearance_mm","dual_fraction",
                            "relative_p95_mm","relative_p95_deg","measured_gap_at_close_mm","target_part",
                            "end_clearance_mm","target_bin","first_airborne_frame","longest_dropout_ms")}
                for field in ("peak_travel_mm","peak_travel_frame","trigger_frames","center_error_frames","contact_ms"):
                    if field in m:item["measurement"][field]=m[field]
            if k=="tracking":
                item["contacts"]={n:p["first_frame"] for n,p in m["contacts"].items() if n!="table"}
            out["observations"].append(item)
    return out
