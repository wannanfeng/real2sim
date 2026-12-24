"""Task 39 recorded-motion replay with a fixed case decomposition and passive bands.

Only the stiffness and damping of the uncertain watch connections can change.
All geometry, inertia, poses, actuator mapping and evidence windows remain fixed.
The wrist annotations for 486 and 487 are separate evidence profiles.
"""
import csv
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
from . import environment

from experiments.io import ROOT, EXAMPLES, load, sha, plain
from experiments.candidate import valid

CORE = ROOT / "scripts/flex39c"
if not CORE.is_dir():
    CORE = ROOT / "projects/39/sim/core"
COMMON = ROOT / "scripts/real2sim"
WHEEL = ROOT / "assets/se3labs/0.0.4/se3labs-0.0.4-py3-none-any.whl"
NAMES = ("figurine_2", "figurine_1", "green_bell_pepper", "yellow_bell_pepper",
         "red_bell_pepper", "black_smartwatch", "red_band_watch", "yellow_band_watch",
         "blue_bin", "orange_bin", "yellow_bin")
GEOMETRY = "housing-4"


def setup():
    for folder in (COMMON, CORE):
        if str(folder) not in sys.path:
            sys.path.insert(0, str(folder))


def source(ep):
    if ep not in (486, 487):
        raise ValueError("No registered watch evidence for this episode")
    return EXAMPLES / f"39-{ep}"


def parameters():
    p = load(CORE / "world39.json")
    def field(obj, value, lo, hi, unit="N m/rad"):
        return dict(object=obj, default=float(value), lo=lo, hi=hi, unit=unit,
                    source="world39.json nominal and engineering search bounds. No hardware measurement.")
    return {
        "digital_k": field("black_smartwatch", p["strap_k_Nm_per_rad"][0], .008, .035),
        "analog_k": field("analog_watches", p["strap_k_Nm_per_rad"][1], .004, .025),
        "analog_d": field("analog_watches", p["strap_d_Nms_per_rad"][1], .00004, .00024, "N m s/rad"),
        "analog_lug_k": field("analog_watches", p["lug_spring"], .00006, .0008),
    }


def settings(model):
    fields = parameters()
    if set(model) != set(fields) or any(not valid(model[k], x["lo"], x["hi"]) for k,x in fields.items()):
        raise ValueError("Invalid watch coefficients")
    p = load(CORE/"world39.json")
    p["strap_k_Nm_per_rad"] = [model["digital_k"], model["analog_k"], model["analog_k"]]
    p["strap_d_Nms_per_rad"][1:] = [model["analog_d"]] * 2
    p["lug_spring"] = model["analog_lug_k"]
    return p


def layout(ep):
    return load(CORE/"layout39.json" if ep == 487 else source(ep)/"layout.json")


def case(ep):
    src = source(ep)
    pins = load(src/"inputs.json")
    if any(sha(src/name) != expected for name,expected in pins.items()):
        raise ValueError("Watch input pin mismatch")
    ann = load(src/"annotations.json")
    if ann["episode"] != ep or ann["obs_sha256"] != pins["obs.npz"]:
        raise ValueError("Wrong watch recording")
    windows = [dict(id=w["id"], start=w["start"], end=w["end"], arm=("left","right")[w["side"]],
                    object=NAMES[w["object"]]) for w in ann["events"]]
    files = [WHEEL, src/"inputs.json", *(src/n for n in pins),
             *(CORE/n for n in ("env39.py", "adapt39.py", "base39.py", "world39.json",
                               "replay39.py", "geometry39.py", "demo39.json", "layout39.json")),
             *(COMMON/n for n in ("arm21.py","geometry19.py","policy17.py","model16.py",
                                  "physics17.py","solve21.py","station.py","yam.py")),
             *(ROOT/"experiments"/n for n in ("watch.py", "surface.py", "trial_inputs.py",
                                               "case_parts.py", "cooked.py", "scene.py"))]
    p = load(CORE/"world39.json")
    masses = np.array(load(src/"inertia.json")["mass"],float).reshape(39)
    totals = [(masses[i]+masses[j:j+8].sum())*1000 for i,j in ((5,15),(6,23),(7,31))]
    fixed = dict(geometry=GEOMETRY, digital_watch_total_g=round(float(totals[0]),4),
                 analog_watch_total_g=round(float(totals[1]),4), grip_mu=p["grip_mu"],
                 physical_scope="SDK case hulls, eight passive strap links per watch. Simulated masses include links.",
                 scope="Analog coefficients are shared by red_band_watch and yellow_band_watch. The black watch uses separate coefficients.",
                 controls="All 14 measured follower channels. Kinematic arms and fingers.",
                 physics_hz=240,source_frames=ann["frames"],extra_hold_frames=0,
                 bands="The red and yellow analog bands should fold. A large final end span may indicate excessive stiffness."
                       if ep==487 else "The right hand should pick up the yellow folded strap, not the adjacent red watch.")
    return dict(task=39,episode=ep,stream="strict-state",
                obs=str(src/"obs.npz"),windows=windows,parameters=parameters(),files=list(map(str,files)),fixed=fixed)


def commands(ep):
    """Use the initial follower sample and each subsequent sample exactly once."""
    with np.load(source(ep)/"obs.npz", allow_pickle=False) as z:
        q = z["q"]
    if q.shape!=(load(source(ep)/"annotations.json")["frames"],14) or not np.isfinite(q).all():
        raise ValueError("Invalid watch follower recording")
    return q[0], q[1:]


def _config(ep,model,out=None):
    return dict(mode="measured",geometry=GEOMETRY,episode=ep,initial=(layout(ep) if out is None else environment.layout(39,ep,out)),params=settings(model))


def solve(ep, out, model):
    """Run the real physics implementation after SimulationApp initialization."""
    from . import strict
    from experiments.trial_inputs import PointLog
    from experiments.cooked import snapshot
    setup()
    import env39 as engine_module
    import replay39 as physical_module
    from experiments.case_parts import split_geometry
    src = source(ep)
    out = Path(out).resolve()
    cfg = _config(ep,model,out)
    split = split_geometry(engine_module, load(src/"inertia.json"), slabs=4)
    with strict.motion(ep,out,src/"obs.npz",physical_module,engine_module,11,8), (out/"pad_points.csv").open("x",newline="") as f:
        class ObservedBatch(engine_module.Batch):
            def __init__(self,*args,**kwargs):
                super().__init__(*args,**kwargs)
                try:
                    snapshot(self.st,self.sid.ToLongInt(),out)
                    self.sim=PointLog(self.sim,self.lookup,self.st,csv.writer(f))
                except Exception:
                    self.close()
                    raise
        # Restore both names after every trial so a warm process never nests observers.
        with patch.object(engine_module,"Core",split), patch.object(engine_module,"Batch",ObservedBatch):
            physical_module.run(out,cfg,full=True,commands=commands(ep),extra=0)


def _probes(ep,ann,records,obs,poses):
    """Track support through release, final band shape and persistent bin retention."""
    readings=[]
    summary={}
    values=obs["values"]
    for w,rec in zip(ann["events"],records,strict=True):
        stage=w["id"]
        if rec["id"]!=stage:
            raise ValueError("Watch stage order changed")
        i=w["object"]
        if i<5:
            continue
        obj=NAMES[i]
        def add(key,kind,value,target,tol,unit,source,origin="guard",required=True):
            readings.append(dict(id=stage+"_"+key, stage=stage, object=obj, kind=kind, value=value,
                                 target=target, tol=tol, unit=unit, source=source, origin=origin,required=required))
        diag={k:rec[k] for k in ("dual_part_fraction","opposed_fraction","opposed_normal_fraction",
               "longest_dropout_ms","peak_lift_mm","other_pinch_ms","post_release_clear","carry_width_mm")}
        diag["surface_p95_mm"]=rec.get("surface_p95_mm")
        summary[stage]=diag
        add("wrong_pinch_ms","max",rec["other_pinch_ms"],0.,50.,"ms",
            "Longest bilateral pinch of a different object during the annotated event.",required=False)
        add("released","min",int(rec["post_release_clear"]),1.,.5,"binary",
            "No contact with the target after the annotated release.")
        if w["expected_part"]=="case":
            add("surface_error","max",rec.get("surface_p95_mm"),1.,1.,"mm",
                "Worst P95 case and fingertip witness distance to the original mesh triangles.")
        if w["outcome"]=="failed":
            add("false_lift","max",rec["peak_lift_mm"],20.,20.,"mm",
                "Wrist annotation of an unsuccessful pinch. Height cutoff is an engineering guard.","proxy")
            continue
        add("two_pad_duty","min",rec["dual_part_fraction"],.85,.20,"fraction",
            "Simultaneous positive pad impulses on the intended case or band over the carry.")
        add("opposed","min",rec["opposed_fraction"],.80,.20,"fraction",
            "Paired contact witnesses across the closure axis, with opposing measured solver normals.")
        add("opposed_normals","min",rec["opposed_normal_fraction"],.80,.20,"fraction",
            "Fraction with normal dot product below -0.5 among dual contacts with valid normals.")
        add("dropout","max",rec["longest_dropout_ms"],50.,50.,"ms",
            "Longest gap in bilateral support of the correct part during carry.")
        add("lift","min",rec["peak_lift_mm"],25.,20.,"mm","Minimum case lift for transport.")
        if "gap_mm" in w:
            add("carry_width","abs",rec["carry_width_mm"],w["gap_mm"],6.,"mm",
                "Recorded follower opening as a proxy for inter-pad clearance.","proxy",False)
        if w["expected_part"]!="strap" and "tcp_rise_mm" in w:
            add("carry_height","abs",rec["peak_lift_mm"],w["tcp_rise_mm"],35.,"mm",
                "Follower TCP rise is a proxy for object lift under a case grasp.","proxy",False)
        if any(other["object"]==i and other["start"]>w["start"] for other in ann["events"]):
            continue
        start=15+(i-5)*8
        ids=[i]+list(range(start,start+8))
        target=ann["target_bins"][str(i)]
        # The reference uses centers of the housing and all eight dynamic links.
        tail=poses[-81:]
        delta=(tail[:,ids,:3]-tail[:,target:target+1,:3])*1000
        # Rotate world offsets into each instantaneous bin frame, using inverse XYZW.
        quat=tail[:,target:target+1,3:]
        quat=quat/np.linalg.norm(quat,axis=2,keepdims=True)
        axis=-quat[:,:,:3]
        t=2*np.cross(axis,delta)
        rel=delta+quat[:,:,3:]*t+np.cross(axis,t)
        allowed=np.array([107.5,57.5])+np.clip((rel[:,:,2:3]-2.)/103,0.,1.)*[24.,16.5]
        inside=(np.abs(rel[:,:,:2])<=allowed).all(2)&(rel[:,:,2]>0)&(rel[:,:,2]<110)
        duty=float(inside.all(1).mean())
        diag["retained_fraction"]=duty
        add("bin_retention","min",duty,1.,.20,"fraction",
            "All nine body centers in the correct bin over the last 80 intervals at 240 Hz.")
        span=1000*np.linalg.norm(poses[:,ids[5],:3]-poses[:,ids[8],:3],axis=1)
        diag.update(initial_span_mm=span[0],end_span_mm=span[-1],
                    minimum_span_after_release_mm=span[int(w["release"][1])*8:].min())
        if ep==487:
            add("end_span","min" if i==5 else "max",values[f"body_{i}_end_span_mm"],
                155. if i==5 else 50.,30.,"mm",
                "Existing visual shape class. Black stays extended, red and yellow fold. Limits approximate the class.",
                "proxy")
    return plain(readings),plain(summary)


def check_mechanics(ep,out,par):
    """Read back case partitions, all body masses and all 24 passive drive coefficients."""
    from pxr import Usd, UsdPhysics as P
    stage=Usd.Stage.Open(str(out/"construction.usdc"))
    expected_mass=np.asarray(load(source(ep)/"inertia.json")["mass"],float).reshape(39)
    bodies=[stage.GetPrimAtPath(f"/World/E000/D{i:02d}") for i in range(39)]
    np.testing.assert_allclose([P.MassAPI(b).GetMassAttr().Get() for b in bodies],expected_mass,rtol=1e-6,atol=1e-9)
    slabs={f"housing_{side}_{k}" for side in (-1,1) for k in range(4)}
    for i in (5,6,7):
        tags=[p.GetCustomDataByKey("sdkCaseGroup") for p in bodies[i].GetChildren() if p.HasAPI(P.CollisionAPI)]
        if (None in tags or len(set(tags))!=len(tags) or len(tags)!=(14 if i==5 else 11)
                or not (slabs if i==5 else {"housing"})<=set(tags)):
            raise ValueError("Wrong registered watch partition")
    for i in range(15,39):
        obj,link=divmod(i-15,8)
        lug=link in (0,5)
        p=par["black_lug"] if obj==0 else par
        k=p["lug_spring"] if lug else par["strap_k_Nm_per_rad"][obj]
        c=p["lug_damp"] if lug else par["strap_d_Nms_per_rad"][obj]
        joint=P.RevoluteJoint(stage.GetPrimAtPath(f"/World/E000/Bend{i}"))
        drive=P.DriveAPI(joint.GetPrim(),"angular")
        actual=[drive.GetStiffnessAttr().Get(),drive.GetDampingAttr().Get()]
        np.testing.assert_allclose(actual,np.deg2rad([k,c]),rtol=1e-6,atol=1e-12)


def measure(ep,out,model):
    from experiments import watch
    from . import scene
    setup()
    out=Path(out)
    ann=load(source(ep)/"annotations.json")
    cfg=load(out/"recipe.json")
    if cfg!=_config(ep,model,out):
        raise ValueError("Watch motion, world, geometry or layout changed")
    check_mechanics(ep,out,cfg["params"])
    initial,expected=commands(ep)
    with np.load(out/"states.npz",allow_pickle=False) as z:
        np.testing.assert_array_equal(z["q"],np.vstack([initial,expected]))
        np.testing.assert_array_equal(z["commands"],expected)
    with patch.object(watch,"audit",scene.audit):
        spec,data,records=watch.measure(out,ann,source(ep)/"obs.npz")
    d=data["diagnostics"]
    if d["contact_granularity"]!="individual_points" or d["cooked_contact"]["status"]!="sampled":
        raise ValueError("Watch pad point or cooked hull log missing")
    d["source"]["cooked.json"]=sha(out/"cooked.json")
    with np.load(out/"substeps.npz",allow_pickle=False) as z:
        poses=z["pose"]
        if poses.shape!=(len(expected)*8+1,39,7) or z["t"].shape!=(len(poses),):
            raise ValueError("Unexpected watch substep duration")
        probes,details=_probes(ep,ann,records,data,poses.astype(float))
    return dict(spec=spec,data=data,probes=probes,command_sha256=d["command_sha256"],diagnostics=details)


def export_visual(ep,out):
    setup()
    from export39 import export
    export(Path(out).resolve())
