"""Batched 480 Hz initial trajectories for rejecting rack misses before full replay.

Use the original free objects, recorded follower joints, active pad hulls, collision
filters and time integration. Save diagnostics for every tested prefix. A translated
lane can differ at float32 precision, so these prefixes are never scored.
"""
import numpy as np

from experiments.io import load, plain
from v11 import environment, hang, strict


def prefix(world, request, out):
    from pxr import UsdPhysics
    from common import matrices

    stop = request["end_frame"]
    if not (isinstance(stop, int) and 109 <= stop <= 390):
        raise ValueError("Expected a rack prefix")
    candidates = request["candidates"]
    n = len(candidates)
    if not 1 <= n <= 36:
        raise ValueError("Expected 1 to 36 lanes")
    layouts, models, heights = [], [], []
    nominal = load(hang.CORE / "layout.json")
    for c in candidates:
        environment.validate(5, 99, c, nominal)
        x = np.array(c["layout"], float)
        x[:, 2] += c["table_mm"]
        layouts.append(x)
        models.append(hang._params(c["model"]))
        heights.append(c["table_mm"])
    q = strict.source(hang.DATA / "obs.npz")
    _, targets = strict.kinematics(q[:stop+1], hang.SUB, models[0]["offset"])

    units = request.get("authoring_units", [1] * n)
    if len(units) != n or not set(units) <= {1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024}:
        raise ValueError("Use a power of two for binary-exact unit conversion")

    class Lane(world.Shape):
        def make_hull(self, v, t, part):
            from pxr import UsdGeom, Gf
            factor = np.full(3, units[self.i], dtype=np.float32)
            if request.get("normalize", False):
                power = np.log2(1 / np.ptp(v, axis=0))
                factor = 2. ** np.rint(np.clip(power, 0, 10))
            if part == "post" and request.get("post_shape"):
                factor = np.array(request["post_shape"][self.i], dtype=np.float32)
            if part == "finger_0" and request.get("tip_shape"):
                factor = np.array(request["tip_shape"][self.i], dtype=np.float32)
            if (factor < 1).any() or (np.log2(factor) % 1 > 0).any():
                raise ValueError("All factors must be exact powers of two")
            if request.get("limit", False) and part not in ("post", "finger_0"):
                factor[:] = 1
            super().make_hull(v * factor, t, part)
            if (factor > 1).any():
                prim = self.st.GetPrimAtPath(self.path + "/hull%d" % (self.cnt - 1))
                mesh = UsdGeom.Mesh(prim)
                mesh.AddScaleOp().Set(Gf.Vec3f(*(1. / factor).tolist()))
                if not np.array_equal(np.asarray(mesh.GetPointsAttr().Get()) / factor, v):
                    raise ValueError("World space geometry was changed")

        def wrist(self, k, par):
            prim = self.st.GetPrimAtPath(self.prefix + f"D{3+k:02d}")
            UsdPhysics.RigidBodyAPI(prim).CreateKinematicEnabledAttr(True)

        def body(self, name, m, *args, **kw):
            if name == "Floor":
                m = m.copy()
                m[2, 3] += heights[self.i] / 1000
            super().body(name, m, *args, **kw)

    class Batch(world.Batch):
        lane_type = Lane

    b = Batch(layouts, np.repeat(targets[:1], n, 0), models)
    try:
        if request.get("cooking_audit", False):
            import omni.physx
            from pxr import UsdGeom, PhysicsSchemaTools, Usd
            from experiments.io import write
            cooker = omni.physx.get_physx_cooking_interface()
            cooked = {}
            for prim in b.st.Traverse():
                if not prim.IsA(UsdGeom.Mesh) or "/D0" not in str(prim.GetPath()):
                    continue
                name = str(prim.GetPath())
                if not name.split("/")[-3] in request.get("cooking_lanes", ["E000"]):
                    continue
                authored = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get())
                m = UsdGeom.Xformable(prim).GetLocalTransformation(Usd.TimeCode.Default())
                factor = [1 / float(m[i][i]) for i in range(3)]
                def save(result, meshes):
                    if len(meshes) != 1:
                        raise RuntimeError("Cooked hull missing " + name)
                    v = np.array([list(v) for v in meshes[0].vertices])
                    key = "_".join(name.split("/")[-3:-1]) + "_" + prim.GetCustomDataByKey("section")
                    cooked[key] = dict(authoring_units=factor, vertices=v, bounds=authored.max(0))
                cooker.request_convex_collision_representation(b.sid.ToLongInt(),
                    PhysicsSchemaTools.sdfPathToInt(name), False, save)
            write(out / "cooked.json", plain(cooked))
        pose = np.empty((len(targets), n, 7, 7), dtype="f4")
        drivers = np.empty((len(targets), n, 20, 7), dtype="f4")
        index = b.order.reshape(n, 7)[:, 3:7].reshape(-1)
        pad_indices = np.ascontiguousarray(index, dtype=np.uint32)
        values = np.zeros((n*7, 7), dtype="f4")
        values[:, 6] = 1
        for k, target in enumerate(targets):
            if k:
                values[index] = np.tile(target[:4], (n, 1))
                values[index, :3] += np.repeat(b.offset, 4, axis=0)
                b.body.set_kinematic_targets(values, pad_indices)
                b.step(np.broadcast_to(target, (n, *target.shape)))
            pose[k] = b.read()
            drivers[k, b.slot[:, 0], b.slot[:, 1]] = b.driver.get_transforms()
            drivers[k, :, :, :3] -= b.offset[:, None]
            if k % 800 == 0:
                print("prefix", k, len(targets), flush=True)
    finally:
        b.close()
    np.savez_compressed(out / "prefix.npz", pose=pose, offsets=b.offset, q=q[:stop+1],
                        time=np.arange(len(targets))/480, targets=targets, kinematic=drivers)
    checks = []
    for lane in range(n):
        checks.append(dict(driver_mm_deg=strict.delta(drivers[:, lane], targets),
                           pad_mm_deg=strict.delta(pose[:, lane, 3:], targets[:, :4])))
    rot = matrices(pose[:, :, 0])
    xyz = 1000 * pose[:, :, 0, :3].astype(float)
    xyz[:, :, 2] -= heights
    return plain(dict(development_only=True, frame=stop, driver_checks=checks,
                      full_state_sha256=strict.signature(q), max_z_mm=xyz[:, :, 2].max(0),
                      final_mm=xyz[-1],
                      yaw_deg=np.rad2deg(np.arctan2(rot[-1, :, 1, 0], rot[-1, :, 0, 0])) % 360,
                      tilt_deg=np.rad2deg(np.arccos(np.clip(rot[-1, :, 2, 2], -1, 1)))))
