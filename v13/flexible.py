"""Audited passive band hypotheses and observability checks.

The SDK supplies the rest surface. The eight links per watch are a derived
model. Neither the bend limits nor the losses are real sensor measurements.
Only the two analog watches share changes. The recorded clock, contacts,
link shapes, masses, pivot locations, drive targets and springs stay fixed.
"""
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
import math

import numpy as np
from scipy.spatial.transform import Rotation

from experiments.io import load, plain, sha, write
from v11 import watch, strict
from v12 import asset_sources as src

SETTINGS = ("curvature_length", "curvature_buckle", "distributed_drag")
RECEIPT = "flexible-receipt.json"
BASE = "/World/E000/"
DRAG = "physxRigidBody:angularDamping"
LUG = (0, 5)
INNER = (1, 2, 3, 4, 6, 7)
ANALOG = watch.NAMES[6:8]


def require(ok, why):
    if not ok:
        raise ValueError(why)


def validate(task, setting):
    require(type(task) is int and task in (5, 17, 39), "Unknown adapter")
    require(setting is None or (task == 39 and type(setting) is str and setting in SETTINGS),
            "Unsupported flexible structure")
    return setting


def dimensions():
    """Independent SDK extrema and the registered five/three-link discretization."""
    src._file(watch.WHEEL, src.SDK)
    catalog = src._catalog(watch.WHEEL, src.SDK)["ROBODOJO-REAL-39"]
    arrays = []
    for i in (5, 6, 7):
        x = src._surface(39, i, catalog[watch.NAMES[i]])[..., 0]
        h = 22. if i == 5 else 18.
        arrays.append(np.repeat([(-x.min()-h)/5, (x.max()-h)/3], [5, 3]))
    require(np.allclose(arrays[1], arrays[2], atol=1e-6, rtol=0), "Analog source spans disagree")
    return np.asarray(arrays)


def profiles(setting, lengths, params):
    """Discrete constant-curvature hypothesis, or projected-area damping proxy.

    For equal curvature, the admissible rotation at an internal joint scales
    with the distance between adjacent link centers. The buckle hypothesis
    discounts the half-buckle beyond the final pivot's flexible material.
    Redistribute the six internal stops with the original total angular span.
    The other hypothesis only redistributes the sum of drag coefficients.
    This does not impose a constant energy loss for different poses.
    """
    validate(39, setting)
    lengths = np.asarray(lengths, float)
    require(lengths.shape == (3, 8) and np.isfinite(lengths).all() and (lengths > 6.).all(),
            "Invalid link spans")
    stops = np.full((3, 8), float(params["strap_limit_deg"]))
    drag = np.full((3, 8), float(params["strap_drag"]))
    stops[0, LUG] = params["black_lug"]["lug_limit"]
    stops[1:, LUG] = params["lug_limit"]
    if setting in SETTINGS[:2]:
        mid = np.array(INNER)
        span = (lengths[1:, mid-1]+lengths[1:, mid])/2
        if setting == "curvature_buckle":
            span[:, -1] -= 6./2
        stops[1:, mid] *= span/span.mean(axis=1, keepdims=True)
    if setting == "distributed_drag":
        # The carrier box overlaps the 6 mm-wide buckle. Count that area once.
        projected = (lengths[1:]-.14)*17.9
        projected[:, -1] += 6.*3.5
        drag[1:] *= projected/projected.mean(axis=1, keepdims=True)
    require(np.all((stops[:, INNER] >= 50.) & (stops[:, INNER] <= 80.)) and
            np.all((drag >= 1.) & (drag <= 1.6)), "Passive profile outside screen")
    return stops, drag


def sensitivity(task, ep, run):
    """Compare observed solver excursions to each stop without re-solving.

    An inactive stop cannot explain a failed acquisition. Predicted clipping
    is a screening signal only, never a substitute for a full replay.
    """
    if task != 39:
        return {}
    run = Path(run)
    with np.load(run/"substeps.npz", allow_pickle=False) as log:
        p = log["pose"]
        n = load(watch.source(ep)/"annotations.json")["frames"]
        require(p.shape == ((n-1)*8+1, 39, 7) and np.isfinite(p).all(),
                "Incomplete watch trajectory")
    spans = dimensions()
    params = load(watch.CORE/"world39.json")
    stops = {s or "baseline":profiles(s, spans, params)[0] for s in (None, *SETTINGS[:2])}
    data = {}
    for i in (6, 7):
        start = 15+(i-5)*8
        ids = np.arange(start, start+8)
        parents = ids-1
        parents[list(LUG)] = i
        r = Rotation.from_quat(p[:, parents, 3:].reshape(-1,4)).inv()*Rotation.from_quat(
            p[:, ids, 3:].reshape(-1,4))
        q = r.as_quat().reshape(-1,8,4)
        require((np.hypot(q[..., 1],q[..., 3]) > 1e-6).all(), "Unobservable Y-axis twist")
        twist = np.degrees(2*np.arctan2(q[..., 1], q[..., 3]))
        angle = np.abs((twist+180)%360-180)[:, INNER]
        data[watch.NAMES[i]] = dict(
            internal_peak_deg=angle.max(axis=0).round(5),
            near_limit_substeps={name:int(np.any(angle >= profile[i-5, INNER]-1., axis=1).sum())
                                 for name,profile in stops.items()})
    return plain(data)


def variants(task, ep, review):
    """Only diagnose a misplaced fold if the object was actually transported."""
    if task != 39:
        return []
    gates = review.get("gates", review)
    carried = set()
    for row in gates.get("interaction",{}).get("rows",[]):
        m = row["metrics"].get("carry",{})
        if (row.get("object") in ANALOG and m.get("dual_fraction",0.) >= .85
                and m.get("peak_clearance_mm",0.) > 25.):
            carried.add(row["object"])
    bad = {r["object"] for r in gates.get("tracking",{}).get("rows",[])
           if r["object"] in carried and any(c.get("test")=="strap end link span mm"
               and c.get("status")=="fail" for c in r["metrics"].get("checks",[]))}
    if not bad:
        return []
    candidates = ["distributed_drag"]
    data = review.get("flex_sensitivity",{})
    for profile in SETTINGS[:2]:
        if any(any(data.get(name,{}).get("near_limit_substeps",{}).get(key,0)>0
                   for key in ("baseline", profile)) for name in bad):
            candidates.append(profile)
    return candidates


@contextmanager
def apply(task, ep, out, setting):
    validate(task,setting)
    if setting is None:
        yield
        return
    from pxr import UsdPhysics as P
    out = Path(out)
    par = load(watch.CORE/"world39.json")
    lengths = dimensions()
    stops, drag = profiles(setting, lengths, par)
    original = strict.motion
    seen = []

    @contextmanager
    def adapted(episode, directory, obs, physical, engine, finger, substeps):
        require(episode == ep and Path(directory).resolve()==out.resolve() and
                (finger,substeps)==(strict.FINGERS[39],strict.STEPS[39]),"Wrong band setup")
        init = engine.Shape.__init__
        def author(lane,*args,**kwargs):
            init(lane,*args,**kwargs)
            require(not seen and lane.i==0 and lane.prefix==BASE,"Expected one watch lane")
            seen.append(True)
            for idx in range(23,39):
                i,j=divmod(idx-15,8)
                if setting=="distributed_drag":
                    lane.st.GetPrimAtPath(BASE+f"D{idx:02d}").GetAttribute(DRAG).Set(float(drag[i,j]))
                elif j not in LUG:
                    joint=P.RevoluteJoint.Get(lane.st, BASE+f"Bend{idx}")
                    joint.GetLowerLimitAttr().Set(float(-stops[i,j]))
                    joint.GetUpperLimitAttr().Set(float(stops[i,j]))
        with patch.object(engine.Shape,"__init__",author), original(
                episode,directory,obs,physical,engine,finger,substeps):
            yield

    with patch.object(strict,"motion",adapted):
        yield
    require(seen,"No band construction captured")
    file = out/"construction.usdc"
    write(out/RECEIPT,dict(task=task,episode=ep,setting=setting,stage=sha(file),sdk=src.SDK))


def readback(task, ep, run, setting):
    """Recompute the profile from source and verify all 24 effective passive stops."""
    validate(task,setting)
    run = Path(run)
    if setting is None:
        require(not (run/RECEIPT).exists(),"Unrequested band construction")
        if task!=39:
            return dict(verified=True,setting=None)
    from pxr import Usd, UsdPhysics as P
    file = run/"construction.usdc"
    if setting is not None:
        require((run/RECEIPT).is_file(), "Missing assembly receipt")
        require(load(run/RECEIPT)==dict(task=task,episode=ep,setting=setting,stage=sha(file),sdk=src.SDK),
                "Wrong assembly receipt")
        if (run/"build-receipt.json").exists():
            require("flex" not in load(run/"build-receipt.json")["settings"],
                    "Use a single flexible hypothesis per trial")
    st = Usd.Stage.Open(str(file))
    par = load(watch.CORE/"world39.json")
    lengths = dimensions()
    stops, drag = profiles(setting, lengths, par)
    for idx in range(15,39):
        i,j=divmod(idx-15,8)
        body=st.GetPrimAtPath(BASE+f"D{idx:02d}")
        joint=P.RevoluteJoint.Get(st,BASE+f"Bend{idx}")
        require(joint and joint.GetAxisAttr().Get()=="Y" and joint.GetJointEnabledAttr().Get(),
                "Band topology differs")
        drive=P.DriveAPI(joint.GetPrim(),"angular")
        sign=-1 if j<5 else 1
        local=par["black_lug"] if i==0 else par
        rest=sign*local.get("lug_rest_deg" if j in LUG else "rest_deg",0.)
        require(not any(a.GetNumTimeSamples() for a in joint.GetPrim().GetAttributes()),
                "Animated band joint")
        require(drive.GetTypeAttr().Get()=="force" and drive.GetTargetVelocityAttr().Get()==0
                and math.isclose(drive.GetTargetPositionAttr().Get(),rest,rel_tol=2e-6),
                "Unexpected band motor")
        for attr,desired in [(joint.GetLowerLimitAttr(),-stops[i,j]),
                             (joint.GetUpperLimitAttr(),stops[i,j]),(body.GetAttribute(DRAG),drag[i,j])]:
            require(not attr.GetNumTimeSamples() and
                    math.isclose(attr.Get(),desired,rel_tol=2e-6),"Unexpected stop or angular damping")
        half=abs(joint.GetLocalPos1Attr().Get()[0])*1000
        require(math.isclose(half,lengths[i,j]/2,rel_tol=2e-6),"Unexpected link pivot span")
    return plain(dict(verified=True,setting=setting,source=src.SDK,joints=24,length_mm=lengths.round(6),
                      absolute_limit_deg=stops.round(6),angular_drag_per_s=drag.round(8),
                      note="Derived eight-link analog band hypotheses. Limits and losses are engineering estimates."))
