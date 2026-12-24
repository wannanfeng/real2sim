"""Fail-closed frame-zero evidence checks, before solving and after settling.

Intrinsic/extrinsic calibration is never refit to a simulation. For each
landmark the pixel residual is measured directly, and the back-projected XY
error is conditional on the tested height. They are not independent samples.
"""
from pathlib import Path
import subprocess

import numpy as np
from scipy.spatial.transform import Rotation

from experiments.io import plain, digest
from v11 import press, watch, hang, strict
from .pose_sources import sources

# Predeclared engineering review limits, not claims of measurement precision.
# Overhead: about 3 mm/px, station LED P95 2.92 px plus manual read noise.
# A wrist at 200-350 mm sees about 1-1.7 px/mm, hand-eye bias is unresolved.
# These are screening limits: a conflicting support calibration blocks a pass.
LIMITS = dict(overhead_px=4., overhead_xy_mm=12., feature_px=6., wrist_px=18.,
              yaw_deg=10., tilt_deg=6., settle_xy_mm=3., settle_z_mm=3.,
              support_z_mm=8., plane_conflict_mm=12., cap_alignment_mm=1.0,
              min_depth_samples=200, min_depth_fraction=.35, max_depth_mad_mm=5.)
NAMES = {17:[*press.BUTTONS,"left_card","middle_card"],39:list(watch.NAMES),5:hang.NAMES}


def _status(rows):
    states = [r["status"] for r in rows]
    if "fail" in states:
        return "fail"
    return "pass" if states and all(v=="pass" for v in states) else "unknown"


def _plane(planes, table):
    """Left and right depth medians must be mutually compatible first."""
    valid = {key:r["median_mm"] for key,r in planes.items()
             if r["n"] >= LIMITS["min_depth_samples"] and r["fraction"] >= LIMITS["min_depth_fraction"]
             and r["mad_mm"] <= LIMITS["max_depth_mad_mm"]}
    rec = dict(table_mm=table, wrist=planes, residual_mm={k:table-v for k,v in valid.items()},
               source="F0 depth, nominal measured FK and Brown rays. Pixels are spatially correlated.")
    if len(valid)!=2:
        return dict(**rec,status="unknown",reason="Insufficient depth support on both wrists")
    spread = np.ptp(list(valid.values()))
    rec["disagreement_mm"] = spread
    if spread>LIMITS["plane_conflict_mm"]:
        return dict(**rec,status="unknown",reason="Conflicting wrist support heights. Recheck hand-eye calibration")
    if max(abs(x) for x in rec["residual_mm"].values())>LIMITS["support_z_mm"]:
        return dict(**rec,status="fail",reason="Table offset exceeds the wrist depth budget")
    return dict(**rec,status="pass",reason="Both wrist estimates support the proposed tabletop")


def _angle(v):
    return float(np.rad2deg(np.arctan2(v[1],v[0])))


def _error(angle, ref, period=360.):
    return (angle-ref+period/2) % period - period/2


def _rounded(a):
    return np.asarray(a).round(4).tolist()


def _poses(task, env, run):
    a = np.asarray(env["layout"],float)
    if a.shape!=(len(NAMES[task]),4) or not np.isfinite(a).all() or not np.isfinite(env["table_mm"]):
        raise ValueError("Invalid pose manifest")
    p = a[:,:3].copy()
    p[:,2] += env["table_mm"]
    r = Rotation.from_euler("z",a[:,3],degrees=True).as_matrix()
    if run is None:
        return p,r,p,r,None
    with np.load(Path(run)/"states.npz",allow_pickle=False) as saved:
        frame = saved["pose"][0].astype(float)
    if (frame.shape!=(strict.BODIES[task],7) or not np.isfinite(frame).all()
            or not np.allclose(np.linalg.norm(frame[:,3:],axis=1),1.,rtol=0,atol=1.e-4)):
        raise ValueError("Invalid first frame")
    xyz = frame[:,:3]*1000.
    rot = Rotation.from_quat(frame[:,3:]).as_matrix()
    ids = [0,1,2,10,11] if task==17 else list(range(len(p)))
    return xyz[ids],rot[ids],p,r,(xyz,rot)


def _metrics(mark, cams, xyz, rot, index, settled):
    """All candidate points use the same rigid transformation per body."""
    top = cams["overhead"]
    local = np.array([0.,0.,mark["local_z"]])
    center = xyz+rot@local
    yaw = _angle(rot[:,0])
    m = dict(origin_mm=_rounded(xyz),yaw_deg=round(yaw,4),
             tilt_deg=float(np.degrees(np.arccos(rot[2,2].clip(-1,1)))))
    if "cap" in mark and settled is not None:
        pos, orientation = settled
        i = mark["cap"]
        center = pos[i]+orientation[i]@local
        m["cap_alignment_mm"] = float(np.linalg.norm(pos[i]-xyz))
    if mark["uv"] is not None:
        observed = np.asarray(mark["uv"])
        model = top.project(center)[0]
        xy = top.plane(observed,center[2])[0,:2]
        m.update(real_px=_rounded(observed),projected_px=_rounded(model),
                 residual_px=_rounded(model-observed),overhead_px=float(np.linalg.norm(model-observed)),
                 reference_xy_at_z_mm=_rounded(xy),landmark_z_mm=float(center[2]),
                 residual_xy_mm=_rounded(center[:2]-xy),overhead_xy_mm=float(np.linalg.norm(center[:2]-xy)))
    if mark.get("wrist"):
        view, measured = mark["wrist"]
        pt = xyz+rot@mark["wrist_local"] if "wrist_local" in mark else center
        wrist = cams[view].project(pt)[0]
        m.update(view=view,real_wrist_px=measured,projected_wrist_px=_rounded(wrist),
                 wrist_px=float(np.linalg.norm(wrist-measured)))
    period = 360.
    if "features" in mark:
        # Invert the ray at each known feature height, then fit one in-plane
        # rotation to the measured relative vectors in the overhead view.
        pts = np.array(mark["features"])
        uv = np.array(mark["feature_uv"])
        world = xyz+pts@rot.T
        lengths = np.linalg.norm(top.project(world)-uv,axis=1)
        m["feature_px"] = float(lengths.max())
        m["feature_residuals_px"] = _rounded(lengths)
        vectors = top.plane(uv,xyz[2]+pts[:,2])[:,:2] - xy
        ref = _angle([(pts[:,:2]*vectors).sum(),
                      (pts[:,0]*vectors[:,1]-pts[:,1]*vectors[:,0]).sum()])
    elif "ends" in mark:
        uv = np.asarray(mark["ends"])
        tips = top.plane(uv,xyz[2])[:,:2]
        ref = _angle(tips[1]-tips[0])
        # The housing is not a proxy for the terminal links after settling.
        # Match both measured strap ends to the simulated free band.
        start = 15+8*(index-5)
        width = 22. if index==5 else 18.
        extents = [-151.,99.7] if index==5 else [-145.,95.5]
        ends = []
        for extent,num,segment in zip(extents,[5,3],[start+4,start+7],strict=True):
            if settled is None:
                ends.append(xyz+rot[:,0]*extent)
            else:
                pos, orientation = settled
                offset = (extent-np.sign(extent)*width)/(2*num)
                ends.append(pos[segment]+orientation[segment,:,0]*offset)
        lengths = np.linalg.norm(top.project(ends)-uv,axis=1)
        m["feature_px"] = float(lengths.max())
        m["feature_residuals_px"] = _rounded(lengths)
    elif "corners" in mark:
        period = 180.
        uv = np.asarray(mark["corners"])
        corners = top.plane(uv,center[2])
        ref = _angle(corners[1]-corners[0]+corners[2]-corners[3])
        # SDK bin bounding lip, exact local half-extents, rounded corners.
        lip = np.array([[-142.5,85.,110.],[142.5,85.,110.],[142.5,-85.,110.],[-142.5,-85.,110.]])
        simulated = top.project(xyz+lip@rot.T)
        lengths = min((np.linalg.norm(np.roll(simulated,k,axis=0)-uv,axis=1) for k in [0,2]),key=np.mean)
        m["feature_px"] = float(lengths.max())
        m["feature_residuals_px"] = _rounded(lengths)
    else:
        m["yaw_evidence"] = {"round":"rotationally symmetric", "passive":"passive numeral center only"}.get(
            mark.get("symmetry"),"insufficient")
        return m
    m.update(reference_yaw_deg=ref, yaw_error_deg=abs(_error(yaw,ref,period)))
    return m


def _blocked(task,reason):
    return dict(status="unknown",rows=[dict(object=name,status="unknown",reason=reason,metrics={},
                                           source="No reliable F0 measurement") for name in NAMES.get(task,[])])


def evaluate(task:int, ep:int, env:dict, run:Path|None=None):
    """Evaluate proposed or physically settled poses against real F0 observations."""
    if task not in NAMES:
        return _blocked(task,"No registered pose adapter")
    try:
        cams,marks,checksums,planes,missing = sources(task,ep)
        if [k["name"] for k in marks] != NAMES[task]:
            raise ValueError("Source body identity mismatch")
        xyz,rot,initial,_,settled = _poses(task,env,run)
    except (OSError, ValueError, IndexError, TypeError, KeyError, RuntimeError, subprocess.SubprocessError) as exc:
        return _blocked(task,"Initial evidence unavailable or invalid ("+type(exc).__name__+")")
    calibration = _plane(planes,env["table_mm"])
    rows = []
    for i,mark in enumerate(marks):
        fail, uncertain = [], list(missing)
        if calibration["status"]=="unknown":
            uncertain.append(calibration["reason"])
        if calibration["status"]=="fail":
            fail.append(calibration["reason"])
        if mark.get("missing"):
            uncertain.append(mark["missing"])
        try:
            m = _metrics(mark,cams,xyz[i],rot[i],i,settled)
        except ValueError as exc:
            m = {}
            uncertain.append(str(exc))
        if run is not None:
            shift = xyz[i]-initial[i]
            m.update(settle_xy_mm=float(np.linalg.norm(shift[:2])),settle_z_mm=abs(float(shift[2])))
        if "overhead_px" not in m:
            uncertain.append("Missing F0 center")
        checks = {name:LIMITS["yaw_deg" if name=="yaw_error_deg" else name]
                  for name in m if name in ("overhead_px","overhead_xy_mm","wrist_px","feature_px","yaw_error_deg",
                                             "tilt_deg","settle_xy_mm","settle_z_mm","cap_alignment_mm")}
        for name,limit in checks.items():
            if not np.isfinite(m[name]) or m[name]>limit:
                # Settling and a tilt relative to the nominated upright are
                # not themselves camera evidence. A curved base can have a
                # different rest angle. Mark these for review when its actual
                # attitude could not be resolved in the source.
                bucket = uncertain if (mark.get("missing") and name in
                    ("settle_xy_mm","settle_z_mm","tilt_deg")) else fail
                bucket.append(f"{name} {m[name]:.3f} > {limit:g}")
        status = "fail" if fail else "unknown" if uncertain else "pass"
        reason = ". ".join(fail+uncertain) if fail or uncertain else "Visible reset landmarks within limits"
        m["limits"] = checks
        rows.append(dict(object=mark["name"],status=status,reason=reason,metrics=m,source=mark["source"]))
    camera_data = {k:dict(K=c.k,distortion=c.d,R=c.r,t_mm=c.t) for k,c in cams.items()}
    return plain(dict(status=_status(rows), rows=rows, calibration=calibration, limits=LIMITS,
                      phase="settled" if run is not None else "preflight", source_frame=0, frame_sha256=checksums,
                      camera_digest=digest(plain(camera_data)),
                      source_digest=digest(plain(dict(landmarks=marks,frames=checksums,cameras=camera_data))),
                      note="All pixels at 640x360. XY conditional on tested height. Relative center and orientation "
                           "are image-based estimates. A camera conflict blocks certification of placement."))
