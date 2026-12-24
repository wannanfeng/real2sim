"""Audited reset-only construction alternatives, shared by all episodes.

The worker can request an exact convex partition, geometry-only preconditioning
or a passive damping hypothesis. No joints are added or removed. The same YAM
surfaces, SDK vertices, masses, material assignment and sensor channels apply.
"""
from contextlib import ExitStack,contextmanager
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch
import math

import numpy as np

from experiments.io import load,write,sha,plain
from v11 import strict,scene,watch
from v12 import assets
from . import build_geometry as geom

FLEX={"lug_damping_low":.75,"lug_damping_high":1.25}
RECEIPT="build-receipt.json"


def validate(task, settings):
    if task not in geom.DEPTH or type(settings) is not dict or set(settings)-{"geometry","flex"}:
        raise ValueError("Unexpected construction settings")
    if "geometry" in settings and settings["geometry"]!="precision":
        raise ValueError("Only registered source-preserving conditioning is allowed")
    if "flex" in settings and (task!=39 or type(settings["flex"])!=str or settings["flex"] not in FLEX):
        raise ValueError("Unregistered passive material hypothesis")
    return settings


def variants(task,ep,review):
    """Offer construction alternatives only for observed failure modes."""
    validate(task,{})
    gates=review.get("gates",review)
    outputs=[]
    if any(r["status"]=="fail" and r["metrics"].get("cooked_max_mm",0)>
           r["metrics"].get("cooked_limit_mm",float("inf")) for r in gates["collision"]["rows"]):
        outputs.append({"geometry":"precision"})
    if task==39:
        supported=set()
        for row in gates.get("interaction",{}).get("rows",[]):
            m=row["metrics"].get("carry",{})
            if (row["object"] in ("red_band_watch","yellow_band_watch")
                    and m.get("dual_fraction",0.)>=.85 and m.get("peak_clearance_mm",0.)>25.):
                supported.add(row["object"])
        if any(row["object"] in supported and any(
                c.get("test")=="strap end link span mm" and c.get("status")=="fail"
                for c in row["metrics"].get("checks",[])) for row in gates.get("tracking",{}).get("rows",[])):
            outputs.extend(dict(flex=k) for k in FLEX)
    return outputs


@contextmanager
def _flex(settings):
    if "flex" not in settings:
        yield
        return
    original=watch.settings
    def passive(model):
        par=original(model)
        # The analog watches share both lug dampers. Keep digital parameters intact.
        par["lug_damp"]*=FLEX[settings["flex"]]
        return par
    with patch.object(watch,"settings",passive):
        yield


@contextmanager
def apply(task,ep,out,settings):
    """Within assets.capture_run, wrap the entire adapter.solve invocation."""
    validate(task,settings)
    if not settings:
        yield
        return
    out=Path(out)
    motion=strict.motion
    records={}
    @contextmanager
    def instrument(episode,directory,obs,physical,engine,finger,substeps):
        if int(episode)!=ep or Path(directory).resolve()!=out.resolve() or finger!=strict.FINGERS[task]:
            raise ValueError("Unexpected model request")
        create=engine.Shape.__init__
        def shape(self,*args,**kwargs):
            create(self,*args,**kwargs)
            if self.i!=0 or records:raise ValueError("Expected one registered construction")
            records.update(geom.process_lane(self,task))
        with patch.object(engine.Shape,"__init__",shape),motion(episode,directory,obs,physical,engine,finger,substeps):
            yield
    with ExitStack() as stack:
        stack.enter_context(_flex(settings))
        if settings.get("geometry"):
            stack.enter_context(patch.object(strict,"motion",instrument))
        yield
    if bool(records)!=bool(settings.get("geometry")):raise ValueError("Missing geometry trace")
    write(out/RECEIPT,dict(task=task,episode=ep,settings=settings,construction=sha(out/"construction.usdc"),records=records))


def readback(task,ep,run,settings):
    """Inspect the actual authored and cooked solids. Reject a missing or altered binding."""
    validate(task,settings)
    run=Path(run)
    receipt=run/RECEIPT
    if not settings:
        if receipt.exists():raise ValueError("Unexpected construction trace")
        return dict(verified=True,settings={},method="registered baseline")
    from pxr import Usd,UsdPhysics as P
    payload=load(receipt)
    file=run/"construction.usdc"
    if (task,ep,settings,sha(file))!=(payload["task"],payload["episode"],payload["settings"],payload["construction"]):
        raise ValueError("Wrong construction or settings")
    stage=Usd.Stage.Open(str(file))
    result=dict(verified=True,settings=settings,receipt_sha256=sha(receipt))
    if settings.get("geometry"):
        active=load(run/assets.COOK)
        if (task,ep,payload["construction"])!=(active["task"],active["episode"],active["construction_sha256"]):
            raise ValueError("Wrong physics snapshot")
        result["geometry"]=geom.verify(task,stage,payload["records"],active["meshes"])
    if settings.get("flex"):
        expected=load(watch.CORE/"world39.json")["lug_damp"]*FLEX[settings["flex"]]
        values=[]
        for i in (23,28,31,36):
            prim=stage.GetPrimAtPath(f"/World/E000/Bend{i}")
            d=P.DriveAPI(prim,"angular")
            geom.require(d.GetTypeAttr().Get()=="force" and d.GetTargetVelocityAttr().Get()==0,
                         "Unexpected motor control")
            actual=math.degrees(d.GetDampingAttr().Get())
            geom.require(math.isclose(actual,expected,rel_tol=2e-6),"Wrong analog damping")
            values.append(actual)
        result["flex"]=dict(analog_lug_damping_Nms_rad=values,origin="Shared engineering sensitivity. Unmeasured.")
    return plain(result)


@contextmanager
def _parts(task,ep,run,settings):
    """Apply the verified partition count while retaining the original geometric gates."""
    readback(task,ep,run,settings)
    depths=geom.DEPTH[task]
    if not settings.get("geometry") or not depths:
        yield
        return
    original=assets.src.items
    audit=scene.audit
    def inventory(current,episode,env):
        if (task,ep)!=(current,episode):raise ValueError("Mismatched inventory")
        return [replace(item,counts=tuple(2**depths[i] if i in depths else c
                  for i,c in zip(item.ids,item.counts,strict=True))) for item in original(current,episode,env)]
    def partition_audit(path,case,spec=None):
        from pxr import Usd,UsdPhysics as P,UsdGeom as G
        if Path(path).resolve()!=(Path(run)/"construction.usdc").resolve():raise ValueError("Different stage")
        result=audit(path,case,spec)
        st=Usd.Stage.Open(str(path))
        counts=([1]*6+[11]*4+(spec or {}).get("digit_colliders",[2,6]) if task==17 else
                [1]*5+[14,11,11]+[9]*3+[11]*4+([1]*7+[2])*3)
        active=[]
        for i,n in enumerate(counts):
            body=st.GetPrimAtPath(f"/World/E000/D{i:02d}")
            colliders=[p for p in body.GetChildren() if p.HasAPI(P.CollisionAPI)]
            expected=2**depths[i] if i in depths else n
            active.append(len(colliders)==expected and all(
                P.CollisionAPI(p).GetCollisionEnabledAttr().Get() for p in colliders))
            if task==17 and i<6:
                geom.require(all(not G.Xformable(p).GetOrderedXformOps() for p in colliders),"Changed cap frame")
                points=np.concatenate([np.asarray(G.Mesh(p).GetPointsAttr().Get(),float) for p in colliders])
                result[f"body_{i}_extent_mm"]=np.ptp(points*1000,axis=0)
        # The v11 flag describes a single hull. Every collider was re-checked
        # above with the exact source decomposition and its full envelope.
        result["active_colliders"]=len(active)==strict.BODIES[task] and all(active)
        geom.require(result["active_colliders"],"Wrong active partition size")
        return result
    with patch.object(assets.src,"items",inventory),patch.object(scene,"audit",partition_audit):
        yield


def measure(task,mod,ep,run,model,settings):
    with _flex(settings),_parts(task,ep,run,settings):
        return strict.measure(task,mod,ep,Path(run),model)


def evaluate(task,ep,env,run,settings):
    with _flex(settings),_parts(task,ep,run,settings):
        return assets.evaluate(task,ep,env,Path(run))
