"""Inventory before simulation and construction/collision readback afterwards.

The reference is a local SDK surface or an explicitly labeled reconstruction.
Scale, support, hollow features, material assignments and dynamic roles are
checked independently of the replay score. No trajectory enters this module.
"""
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
import math

import numpy as np

from experiments.io import load, write, plain, sha
from v11 import materials, scene, strict
from . import asset_geometry as geo
from . import asset_sources as src

BASE = "/World/E000/"
COOK = "asset-cooked.json"


def capture(stage, stage_id, out):
    """Read every active convex shape in the registered physics lane."""
    from pxr import UsdPhysics as P, UsdGeom, PhysicsSchemaTools
    import omni.physx
    cooker = omni.physx.get_physx_cooking_interface()
    meshes = {}
    for p in stage.Traverse():
        path = str(p.GetPath())
        if not path.startswith(BASE+"D") or not p.IsA(UsdGeom.Mesh) or not p.HasAPI(P.CollisionAPI):
            continue
        def save(status, chunks, name=path):
            if len(chunks) == 1:
                meshes[name] = [list(v) for v in chunks[0].vertices]
        cooker.request_convex_collision_representation(stage_id,
            PhysicsSchemaTools.sdfPathToInt(path), False, save)
        if not meshes.get(path):
            raise ValueError("Incomplete PhysX readback "+path)
    if not meshes:
        raise ValueError("No asset colliders in the active scene")
    return meshes


@contextmanager
def capture_run(task, ep, out):
    """Use from the isolated Isaac worker around the adapter's solve.

    Observe the one lane at reset after settling and before its first control.
    No shape or state writes and no extra physics steps occur.
    """
    original = strict.motion
    dest = Path(out)
    seen = []

    @contextmanager
    def observe(episode, directory, obs, physical, engine, finger, substeps):
        if (ep != episode or Path(directory).resolve() != dest.resolve()
                or strict.FINGERS[task] != finger or strict.STEPS[task] != substeps):
            raise ValueError("Unexpected asset capture context")
        class ObserveBatch(engine.Batch):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                try:
                    if self.n != 1 or seen:
                        raise ValueError("Expected one strict scene")
                    seen.append(True)
                    meshes = capture(self.st, self.sid.ToLongInt(), dest)
                    write(dest/COOK, dict(task=task, episode=ep,
                        construction_sha256=sha(dest/"construction.usdc"), meshes=meshes,
                        mass_kg=self.body.get_masses()[self.order].reshape(-1)))
                except Exception:
                    self.close()
                    raise
        with patch.object(engine, "Batch", ObserveBatch), original(
                episode, directory, obs, physical, engine, finger, substeps):
            yield

    with patch.object(strict, "motion", observe):
        yield
    if not seen:
        raise ValueError("No live collision capture")


def _body(index):
    return f"D{index:02d}" if isinstance(index, int) else index


def _match(x, value, what):
    if x is None or not math.isclose(x, value, abs_tol=1.e-8, rel_tol=2.e-6):
        raise ValueError(f"{what} expected {value}, read {x}")


def _require(ok, what):
    if not ok:
        raise ValueError(what)


def _record(item):
    config = dict(source=geo.source_info(item.tri), bodies=[_body(i) for i in item.ids],
                  provenance=item.provenance, shapes_per_body=list(item.counts),
                  mass_kg=list(item.mass), static_mu=list(item.mu),
                  material_origin="Model coefficient. Agreement with the physical object is unverified.")
    for value in (*item.mass, *item.mu):
        if value is not None:
            _require(math.isfinite(value) and value > 0., "Invalid configured mass or friction")
    return dict(object=item.name, status="pass", reason="Source and model inventory checked. Construction pending.",
                metrics=config, source=item.source)


def _filtered(stage, task):
    """Only each opposed finger, its own palm and its camera are filtered."""
    from pxr import UsdPhysics as P
    first = strict.FINGERS[task]
    expected = {}
    for i in range(4):
        palm = 7+5*(i//2)
        expected[BASE+_body(first+i)] = sorted([BASE+_body(first+(i^1)),
            BASE+f"K{palm:02d}", BASE+f"K{palm+1:02d}"])
    observed = {}
    for p in stage.Traverse():
        _require(not p.IsA(P.CollisionGroup), "Unregistered collision group")
        rel = p.GetRelationship("physics:filteredPairs")
        if p.HasAPI(P.FilteredPairsAPI) or (rel and rel.GetTargets()):
            _require(p.HasAPI(P.FilteredPairsAPI), "Unregistered collision filter")
            observed[str(p.GetPath())] = sorted(str(x) for x in
                P.FilteredPairsAPI(p).GetFilteredPairsRel().GetTargets())
    _require(expected == observed, "Unexpected filtered collision pair")
    return observed


def _shells(stage):
    """Compare active triangle-mesh colliders to the original I2RT STLs."""
    from pxr import UsdPhysics as P, UsdGeom as G
    info = {}
    cache = G.XformCache()
    for i, (key, ref) in enumerate(src.shell_faces().items(), 4):
        body = stage.GetPrimAtPath(BASE+f"K{i:02d}")
        _require(body and body.HasAPI(P.RigidBodyAPI) and
                 P.RigidBodyAPI(body).GetKinematicEnabledAttr().Get()
                 and P.RigidBodyAPI(body).GetRigidBodyEnabledAttr().Get(), "Missing YAM body "+key)
        tf = np.array(cache.GetLocalToWorldTransform(body))[:3,:3]
        _require(np.allclose(tf @ tf.T, np.eye(3), rtol=0, atol=1e-6)
                 and np.linalg.det(tf) > 0, "Scaled YAM link "+key)
        shapes = [p for p in body.GetChildren() if p.HasAPI(P.CollisionAPI)]
        _require(len(shapes) == 1, "Missing or extra YAM collider "+key)
        p = shapes[0]
        _require(p.IsA(G.Mesh) and p.GetCustomDataByKey("part21") == key
                 and P.CollisionAPI(p).GetCollisionEnabledAttr().Get()
                 and P.MeshCollisionAPI(p).GetApproximationAttr().Get() == "none"
                 and not G.Xformable(p).GetOrderedXformOps()
                 and not any(a.GetNumTimeSamples() for a in p.GetAttributes()),
                 "Incorrect YAM shell "+key)
        mesh = G.Mesh(p)
        v = np.asarray(mesh.GetPointsAttr().Get())
        t = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
        _require(np.all(np.asarray(mesh.GetFaceVertexCountsAttr().Get()) == 3)
                 and t.size == len(ref)*3 and np.all(t >= 0)
                 and np.array_equal(v[t.reshape(-1,3)], ref), "YAM STL mismatch "+key)
        info[key] = len(ref)
    return info


class _Scene:
    def __init__(self, task, ep, path, env):
        from pxr import Usd, UsdPhysics as P, UsdGeom as G
        self.P, self.G, self.task = P, G, task
        construction = path/"construction.usdc"
        self.stage = Usd.Stage.Open(str(construction))
        self.cache = G.XformCache()
        _match(G.GetStageMetersPerUnit(self.stage), 1., "Stage meters per unit")
        _match(P.GetStageKilogramsPerUnit(self.stage), 1., "Stage kilograms per unit")
        _require(G.GetStageUpAxis(self.stage) == G.Tokens.z, "Wrong stage up axis")
        self.meshes, self.mass = {}, None
        self.mode = "Authored USD only"
        if (path/COOK).is_file():
            packet = load(path/COOK)
            _require(packet["task"] == task and packet["episode"] == ep
                     and packet["construction_sha256"] == sha(construction), "Wrong PhysX snapshot")
            self.meshes = packet["meshes"]
            self.mass = np.asarray(packet["mass_kg"], float)
            self.mode = "PhysX reset snapshot and USD"
        elif (path/"cooked.json").is_file():
            self.meshes = load(path/"cooked.json")
            self.mode = "Legacy PhysX snapshot and USD"
            file = path/("inertia.json" if task == 39 else "geometry.json")
            if file.is_file():
                self.mass = np.asarray(load(file)["mass"], float).reshape(-1)
        if self.mass is not None:
            _require(self.mass.shape == (strict.BODIES[task],) and np.isfinite(self.mass).all(),
                     "Incomplete runtime masses")
        self.filters = _filtered(self.stage, task)
        self.shells = _shells(self.stage)
        self.coefs = materials.readback(task, construction, env["model"])
        if task in (17, 39):
            spec = load(src.press.packet(ep)/"reference.json") if task == 17 else None
            data = scene.audit(construction, f"{task}-{ep}", spec)
            _require(data["joint_topology"], "Invalid body/joint topology")
            if task == 39:
                _require(data["passive_band_axes"], "Missing passive band limits or hinges")
            else:
                fixed = load(src.press.CORE/"world.json")
                for j in range(3):
                    _match(data[f"slider_{j}_mm"], fixed["stroke_mm"], "Slider stroke in mm")
        else:
            _require(not any(p.IsA(P.Joint) for p in self.stage.Traverse()), "Unexpected mug joint")
        lane = self.stage.GetPrimAtPath(BASE.rstrip("/"))
        expected = {_body(k) for k in range(strict.BODIES[task])}
        _require({p.GetName() for p in lane.GetChildren() if p.GetName().startswith("D")} == expected,
                 "Unexpected or missing body")
        for p in self.stage.Traverse():
            if p.HasAPI(P.CollisionAPI):
                parent = p.GetParent().GetName()
                if str(p.GetParent().GetPath()) in {BASE+f"K{i:02d}" for i in range(4, 20)}:
                    continue
                _require(parent in expected|{"Floor"} and str(p.GetParent().GetPath()) == BASE+parent,
                         "Unregistered collider "+str(p.GetPath()))

    def _material(self, p, mu):
        P = self.P
        targets = p.GetRelationship("material:binding:physics").GetTargets()
        _require(len(targets) == 1, "Missing or ambiguous physics material")
        material = self.stage.GetPrimAtPath(targets[0])
        mat = P.MaterialAPI(material)
        _match(mat.GetStaticFrictionAttr().Get(), mu, "Static friction")
        _match(mat.GetDynamicFrictionAttr().Get(), .83*mu, "Dynamic friction")
        _match(mat.GetRestitutionAttr().Get(), 0., "Restitution")
        combine = material.GetAttribute("physxMaterial:frictionCombineMode").Get()
        _require(combine == ("max" if mu >= 1 else "multiply"), "Wrong friction combination")
        _match(p.GetAttribute("physxCollision:restOffset").Get(), 0., "Rest offset")
        _match(p.GetAttribute("physxCollision:contactOffset").Get(),
               .0002 if self.task == 5 else .00045, "Contact offset")

    def _rigid(self, body, mass, kin):
        P = self.P
        _require(bool(body), "Missing rigid body")
        if mass is None:
            _require(not body.HasAPI(P.RigidBodyAPI), "Table is mobile")
        else:
            api = P.RigidBodyAPI(body)
            _require(body.HasAPI(P.RigidBodyAPI) and api.GetRigidBodyEnabledAttr().Get()
                     and bool(api.GetKinematicEnabledAttr().Get()) == kin, "Wrong mobility")
            _match(P.MassAPI(body).GetMassAttr().Get(), mass, "Authored mass in kg")
        _require(not any(a.GetNumTimeSamples() for a in body.GetAttributes()), "Animated construction body")
        tf = np.array(self.cache.GetLocalToWorldTransform(body))
        _require(np.allclose(tf[:3,:3] @ tf[:3,:3].T, np.eye(3), rtol=0, atol=1e-6)
                 and np.linalg.det(tf[:3,:3]) > 0, "Non-rigid body transform")
        return tf

    def check(self, item, row):
        P, G = self.P, self.G
        solids, missing, failures, errors = [], [], [], {}
        meshes = 0
        masses = []
        ref = None
        for i, count, mass, mu in zip(item.ids, item.counts, item.mass, item.mu, strict=True):
            body = self.stage.GetPrimAtPath(BASE+_body(i))
            tf = self._rigid(body, mass, item.kind == "finger")
            if ref is None:
                ref = np.linalg.inv(tf)
            if mass is not None and self.mass is not None:
                _match(self.mass[i], mass, "PhysX mass in kg")
                masses.append(self.mass[i])
            children = [p for p in body.GetChildren() if p.HasAPI(P.CollisionAPI)]
            _require(len(children) == count, "Wrong number of colliders on "+_body(i))
            for p in children:
                _require(P.CollisionAPI(p).GetCollisionEnabledAttr().Get(), "Disabled collision")
                _require(not any(a.GetNumTimeSamples() for a in p.GetAttributes()), "Animated collision")
                self._material(p, mu)
                name = str(p.GetPath())
                if p.IsA(G.Cube):
                    v = geo.box(np.zeros(3), np.repeat(G.Cube(p).GetSizeAttr().Get(), 3))
                elif p.IsA(G.Mesh):
                    _require(P.MeshCollisionAPI(p).GetApproximationAttr().Get() == "convexHull",
                             "Unexpected collision approximation")
                    _require(not G.Xformable(p).GetOrderedXformOps(), "Scaled or shifted collider")
                    meshes += 1
                    v = np.asarray(G.Mesh(p).GetPointsAttr().Get(), float)
                    key = name
                    if self.task == 5 and self.mode.startswith("Legacy"):
                        key = _body(i)+"_"+p.GetCustomDataByKey("section")
                    if key in self.meshes:
                        actual = np.asarray(self.meshes[key], float)
                        e = geo.support_error(v*1000., actual*1000.)
                        errors[key] = e
                        if e > (geo.PAD_COOK_MM if item.kind == "finger" else geo.COOK_MM):
                            failures.append("cooked_support")
                        v = actual
                    else:
                        missing.append(key)
                else:
                    raise ValueError("Unsupported collider "+name)
                x = np.array(self.cache.GetLocalToWorldTransform(p)) @ ref
                solids.append(1000.*(v @ x[:3,:3]+x[3,:3]))
        info, issues = geo.compare(item.tri, solids, item.kind)
        holes = geo.openings(item.name, solids)
        for key, probes in holes.items():
            if probes["blocked"]:
                failures.append(key+" blocked")
        failures.extend(issues)
        metrics = row["metrics"]
        if item.kind == "finger":
            contact = geo.pad_face(item.tri, solids, int(item.name[-1]))
            metrics["active_pad"] = contact
            if contact["p95_abs_mm"] > contact["p95_limit_mm"]:
                failures.append("active_pad")
        metrics.update(geometry=info, openings=holes, mesh_count=meshes,
                       support_error_mm_by_hull=errors,
                       cooked_count=len(errors), missing_cooked=missing,
                       worst_hull=max(errors, key=errors.get) if errors else None,
                       cooked_max_mm=max(errors.values()) if errors else None,
                       cooked_limit_mm=geo.PAD_COOK_MM if item.kind == "finger" else geo.COOK_MM,
                       measured_mass_kg=masses, active_shape_readback=self.mode,
                       dynamic_role="static" if item.name == "table" else
                           "kinematic" if item.kind == "finger" else "dynamic")
        if failures:
            row.update(status="fail", reason="Outside geometry limits: "+", ".join(sorted(set(failures))))
        elif missing or (self.mass is None and item.name != "table"):
            row.update(status="unknown", reason="Incomplete PhysX hull or mass readback.")
        else:
            row.update(status="pass", reason="Model implementation verified within the registered geometric limits.")


def evaluate(task: int, ep: int, env: dict, run: Path | None = None):
    """Produce JSON with one row per logical object, including passive objects."""
    rows = []
    phase = "source" if run is None else "construction"
    world = None
    try:
        items = src.items(task, ep, env)
        if run is not None:
            world = _Scene(task, ep, Path(run), env)
        for item in items:
            try:
                row = _record(item)
                rows.append(row)
            except Exception as exc:
                rows.append(dict(object=item.name, source=item.source, status="fail",
                                 reason=f"{type(exc).__name__} {exc}", metrics={}))
                continue
            if world is not None:
                try:
                    world.check(item, row)
                except Exception as exc:
                    row.update(status="fail", reason=f"{type(exc).__name__} {exc}")
    except Exception as exc:
        missing = isinstance(exc, (FileNotFoundError, ImportError))
        rows.append(dict(object="scene", source=phase, status="unknown" if missing else "fail",
                         reason=f"{type(exc).__name__} {exc}", metrics={}))
    statuses = {r["status"] for r in rows}
    status = "fail" if "fail" in statuses else ("pass" if statuses == {"pass"} else "unknown")
    return plain(dict(status=status, rows=rows, phase=phase, sdk_sha256=src.SDK, yam_manifest_sha256=src.YAM,
        verified_shell_faces=world.shells if world else {}, filtered_pairs=world.filters if world else {},
        verified_coefficients=world.coefs if world else {},
        notes=["The source-only check cannot certify constructed or cooked collision geometry.",
               "Coefficients are model parameters, not independently measured physical values.",
               "Convex volume sums may double-count overlaps. Directional envelopes include interior voids.",
               "Sampling covers visible outer surfaces along three axes and selected interior probes."]))
