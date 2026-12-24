"""Conservative Pareto checks across episodes, objects, action phases and solver probes."""
from collections import Counter
from math import fsum,isfinite
from . import graph


def objective(r):
    v=r["row"]["verdict"]
    q=r["review"]["summary"]
    gates=r["review"]["gates"]
    cooked=[x["metrics"].get("cooked_max_mm") for x in gates["collision"]["rows"]]
    cooked=[x for x in cooked if x is not None]
    p=r["probe"]
    numerical=max(x["position_peak_mm"] for y in p["convergence"] for x in y["objects"].values())
    grip=0.
    for row in gates["interaction"]["rows"]:
        if row["metrics"].get("expected")=="failed":continue
        m=row["metrics"].get("hold",row["metrics"].get("carry",{}))
        grip+=float(m.get("dual_fraction") or 0.)+min(max(float(m.get("peak_clearance_mm") or 0.),0.),25.)/25.
    return dict(contact_credit=grip,accepted=int(v["accepted"]),crf=v["score"],events=q["counts"]["interaction"].get("pass",0),
                prefix=q["passed_event_prefix"],object_passes=q["counts"]["tracking"].get("pass",0),
                prerequisites=q["passed_prerequisites"],pose=q["registration_loss"],
                initial_passes=q["counts"]["initial"].get("pass",0),settled_passes=q["counts"]["settled"].get("pass",0),
                geometry_passes=q["counts"]["collision"].get("pass",0),solver_ok=int(p["status"]=="pass"),
                cooked_sum_mm=fsum(cooked) if cooked else None,solver_peak_mm=numerical)


def protections(r):
    v=r["row"]["verdict"]
    locked=set(r["review"]["summary"]["protected"])
    if v["crf_only_accepted"]:locked.add("crf")
    if v["accepted"]:locked.add("accepted")
    p=r["probe"]
    for item in [*p["convergence"],p["same_clock"]]:
        locked.update("solver/"+str(item["hz"])+"/"+obj for obj,x in item["objects"].items() if x["status"]=="pass")
    locked.update("unit/"+obj for obj,x in p["fixtures"]["objects"].items() if x["status"]=="pass")
    return locked


def regressions(a,b):
    lost=set(graph.regressions(a["graph"],b["graph"])) | (protections(a)-protections(b))
    # A newly observed failure is never hidden by a decrease in unknowns.
    for k,gate in a["review"]["gates"].items():
        for x,y in zip(gate["rows"],b["review"]["gates"][k]["rows"],strict=True):
            if x["object"]!=y["object"] or x.get("stage")!=y.get("stage"):raise ValueError("Row mismatch")
            if k in ("initial","settled") and set(x["metrics"].get("limits",{}))-set(y["metrics"].get("limits",{})):
                lost.add(k+"/"+x["object"]+"/missing pose evidence")
            if k=="collision" and x["metrics"].get("cooked_max_mm") is not None and y["metrics"].get("cooked_max_mm") is None:
                lost.add(k+"/"+x["object"]+"/missing cooked evidence")
            if x["status"]=="unknown" and y["status"]=="fail":
                lost.add(k+"/"+str(y.get("stage","reset"))+"/"+y["object"]+"/new_failure")
    return sorted(lost)


def gain(a,b,kind):
    """Compare the targeted quantity. A numerical setting never wins on CRF."""
    def less(k):
        return a[k] is not None and b[k] is not None and b[k]+1.e-6<a[k]
    if kind=="solver":
        return b["solver_ok"]>a["solver_ok"] or (b["solver_peak_mm"]<a["solver_peak_mm"]*.90)
    if b["accepted"]>a["accepted"]:return True
    if kind=="geometry":
        return b["geometry_passes"]>a["geometry_passes"] or less("cooked_sum_mm")
    if kind=="contact_pose":
        return b["prefix"]>a["prefix"] or b["events"]>a["events"] or b["contact_credit"]>a["contact_credit"]+.01
    if kind=="combined":
        return less("cooked_sum_mm") and (less("pose") or b["events"]>a["events"])
    if kind in ("local_pose","register","sweep"):
        return b["initial_passes"]+b["settled_passes"]>a["initial_passes"]+a["settled_passes"] or less("pose")
    return any(b[k]>a[k] for k in ("prefix","events","object_passes","prerequisites","solver_ok")) or b["crf"]>a["crf"]+.001


def compare(owner,incumbent,candidate,results,kind):
    before=[];after=[];lost=[];improvements=[]
    for i,j in zip(incumbent,candidate,strict=True):
        a,b=results[i],results[j]
        assert a["row"]["episode"]==b["row"]["episode"]
        x,y=objective(a),objective(b)
        before.append(x);after.append(y)
        lost.extend(f"{j}/{tag}" for tag in regressions(a,b))
        if b["row"]["verdict"]["status"]=="invalid":lost.append(j+"/invalid")
        if y["crf"]<x["crf"]-.005:lost.append(j+"/lower CRF")
        if not all(v is None or isfinite(v) for v in y.values()):raise ValueError("Nonfinite target measurement")
        if kind in ("sweep","local_pose","register","combined","cross") and x["pose"] is not None and (
            y["pose"] is None or y["pose"]>x["pose"]+.005):lost.append(j+"/registration error increased")
        if kind in ("combined","geometry","cross") and x["cooked_sum_mm"] is not None and (
            y["cooked_sum_mm"] is None or y["cooked_sum_mm"]>x["cooked_sum_mm"]+.001):lost.append(j+"/increased hull error")
        if kind=="solver" and y["solver_peak_mm"]>x["solver_peak_mm"]*1.05+.01:lost.append(j+"/increased solver deviation")
        if kind=="contact_pose" and y["contact_credit"]+.01<x["contact_credit"]:lost.append(j+"/weaker contact")
        improvements.append(gain(x,y,kind))
    promoted=not lost and any(improvements)
    reason=("Regression on a protected observation" if lost else
            "Measured improvement with retained evidence" if promoted else "No improvement on the targeted measurement")
    return dict(owner=owner,incumbent=incumbent,candidate=candidate,operator=kind,promoted=promoted,reason=reason,
                regressions=lost,before=before,after=after)
