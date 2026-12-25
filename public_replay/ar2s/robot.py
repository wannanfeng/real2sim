"""Two force-driven YAM articulations for a constructed PhysX scene.

The vendor link, joint and inertia frames live in MJCF. The scene's K04..K19
and four D pad prims live in mesh and tool frames. The fixed transforms below
change coordinates between them without changing the robot or task scale.
All runtime commands go to drives. No link, joint or object is reset at runtime.
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
from hashlib import sha256
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.spatial import ConvexHull

from . import yam


ENV = "/World/E000"
SIDES = ("left", "right")
SHELLS = tuple(
    side + "_" + part
    for names in (("link1", "link2", "link3", "gripper", "camera"), ("base", "link4", "link5"))
    for side in SIDES
    for part in names
)
TRAVEL = 0.04695  # m / finger at full opening, verified against both MJCF slides
GRIP = [6, 13]


@dataclass(frozen=True)
class Control:
    """SI per-motor model estimates. Gains are Nm/rad for hinges, N/m for slides."""

    kp: tuple = (80., 80., 80., 10., 10., 10., 12500., 12500.)
    kd: tuple = (5., 5., 5., 1.5, 1.5, 1.5, 55., 55.)
    max_force: tuple = (18., 18., 18., 8., 8., 8., 32., 32.)
    gravity_factor: tuple = (1., 1.1, 1.1, 1.2, 1., 1., 1., 1.)
    delay_s: float = 1.0/60
    gripper_slew_per_s: float = 1.14
    jaw_anti_windup: bool = True


def _q14(value):
    q = np.asarray(value, dtype=float)
    if q.shape != (14,) or not np.isfinite(q).all():
        raise ValueError("Expected one finite 14-channel vector")
    return q


def _substeps(hz):
    if not (hz >= 30 and hz % 30 == 0):
        raise ValueError("Choose an integer multiple of the 30 Hz demonstration rate")
    return int(hz // 30)


def _axis_frame(axis):
    x = axis / np.linalg.norm(axis)
    y = np.cross(x, np.eye(3)[np.argmin(abs(x))])
    y /= np.linalg.norm(y)
    return yam.xf([0, 0, 0], np.column_stack([x, y, np.cross(x, y)]))


def _quat(mat):
    from pxr import Gf

    return Gf.Quatf(*np.roll(Rotation.from_matrix(mat[:3, :3]).as_quat(), 1).tolist())


def _vec(mat):
    from pxr import Gf

    return Gf.Vec3f(*mat[:3, 3].tolist())


def _pose(prim, mat):
    from pxr import Gf

    prim.GetAttribute("xformOp:translate").Set(Gf.Vec3d(_vec(mat)))
    ori = prim.GetAttribute("xformOp:orient")
    rot = _quat(mat)
    ori.Set(Gf.Quatd(rot) if str(ori.GetTypeName()) == "quatd" else rot)


def _regions(triangles, axis, cuts):
    """Split source triangles at planes; a crossing triangle yields a triangle and a quad."""
    for cut in cuts:
        lower = triangles[:, :, axis] < cut
        counts = lower.sum(axis=1)
        pieces = [[triangles[counts == 0]], [triangles[counts == 3]]]
        for below in (0, 1):
            take = counts == (1 if below else 2)
            if not np.any(take):
                continue
            tri = triangles[take]
            k = (lower[take] == below).argmax(axis=1)
            i = np.arange(len(tri))
            a = tri[i, k]
            b = tri[i, (k + 1) % 3]
            c = tri[i, (k + 2) % 3]

            def crossing(other):
                d = other - a
                return a + d * ((cut - a[:, axis]) / d[:, axis])[:, None]

            u, v = crossing(b), crossing(c)
            pieces[below].append(np.stack((a, u, v), axis=1))
            pieces[1-below].extend([np.stack((b, c, v), axis=1), np.stack((v, u, b), axis=1)])
        yield np.concatenate(pieces[1])
        triangles = np.concatenate(pieces[0])
    yield triangles


# Mesh-local section planes (mm) near CAD transitions in the pinned I2RT meshes.
# A whole-link convex hull bridges the palm recess and both camera and elbow brackets.
SECTIONS = {
    "base": (0, (120, 166, 177)),
    "link1": (1, (6, 13, 41, 72, 77)),
    "link2": (2, (53, 98, 228, 247)),
    "link3": (2, (72, 91, 181, 232, 260)),
    "link4": (0, (-27, -10, 18)),
    "link5": (0, (-20, 14, 32)),
    "gripper": (2, (-126, -117, -74)),
    "camera": (2, (-52, -34, -23, -18)),
    "tip": (2, (-67, -57, -47, -34, -20, -4.5)),
}


def _sections(triangles, kind):
    axis, cuts = SECTIONS[kind]
    for i, slab in enumerate(_regions(triangles, axis, np.asarray(cuts) / 1000)):
        if kind == "tip" and 1 <= i <= 5:
            # The pinion rack crosses the midline. Preserve the two pad flanks.
            yield from _regions(slab, 0 if i == 1 else 1, [0.])
        elif kind == "tip" and i == 6:
            # Give the central half of the ~27 mm closing face an independent
            # hull. A single tip hull loses the shallow curvature when cooked.
            yield from _regions(slab, 1, [-.0068, .0068])
        elif kind == "gripper" and i < 2:
            yield from _regions(slab, 1, [.017, .076])
        elif kind == "camera" and i == 1:
            yield from _regions(slab, 1, [.016])
        else:
            yield slab


def _hull(points):
    unique = np.unique(np.round(points, 9), axis=0)
    hull = ConvexHull(unique)
    faces = hull.simplices.copy()
    a, b, c = unique[faces].transpose(1, 0, 2)
    reverse = (np.cross(b - a, c - a) * hull.equations[:, :3]).sum(axis=1) < 0
    faces[reverse] = faces[reverse, ::-1]
    vertices = np.sort(hull.vertices)
    return unique[vertices].astype("f"), np.searchsorted(vertices, faces).astype("i")


def source_mesh(prim, path, transform, pad):
    from pxr import UsdGeom as G, UsdPhysics as P, UsdShade, PhysxSchema as X, Vt, Gf
    if not path.is_relative_to(yam.ROOT):
        raise ValueError("Unregistered mesh")
    layout=[("normal","<f4",3),("tri","<f4",(3,3)),("end","u2")]
    tris=np.fromfile(path,offset=84,dtype=layout)["tri"].astype(float)
    vertices=tris.reshape(-1,3)@transform[:3,:3].T+transform[:3,3]
    vertices=np.ascontiguousarray(vertices,dtype=np.float32)
    geom=G.Mesh.Define(prim.GetStage(),prim.GetPath().AppendChild("CAD"))
    geom.CreateSubdivisionSchemeAttr().Set("none")
    geom.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(vertices))
    geom.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(tris),3,dtype=np.int32)))
    geom.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.arange(len(vertices),dtype=np.int32)))
    geom.CreateDisplayColorAttr([Gf.Vec3f(*((.12,.20,.25) if pad else (.66,.71,.76)))])
    geo=geom.GetPrim()
    P.CollisionAPI.Apply(geo)
    P.MeshCollisionAPI.Apply(geo)
    setup=X.PhysxCollisionAPI.Apply(geo)
    setup.CreateRestOffsetAttr(0.)
    setup.CreateContactOffsetAttr(.0003)
    UsdShade.MaterialBindingAPI.Apply(geo)
    geo.CreateRelationship("material:binding:physics",False).SetTargets(["/World/Pad" if pad else "/World/Arm"])
    X.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.)


def _colliders(prim, kind):
    """Keep original triangles for display. Use partitioned convex shapes for contact."""
    from pxr import UsdPhysics as P, UsdGeom as G, UsdShade, PhysxSchema as X

    source, = [c for c in prim.GetChildren() if c.HasAPI(P.CollisionAPI)]
    mesh = G.Mesh(source)
    v = np.asarray(mesh.GetPointsAttr().Get(), dtype=float)
    faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
    rest = source.GetAttribute("physxCollision:restOffset").Get()
    margin = source.GetAttribute("physxCollision:contactOffset").Get()
    source.RemoveAPI(P.CollisionAPI)
    source.RemoveAPI(P.MeshCollisionAPI)
    source.RemoveAPI(X.PhysxCollisionAPI)
    material = source.GetRelationship("material:binding:physics").GetTargets()
    if len(material) != 1 or margin is None or rest is None:
        raise ValueError(f"Missing robot material or contact values on {source.GetPath()}")
    count = 0
    for slab in _sections(v[faces], kind):
        if slab.size == 0:
            continue
        points, f = _hull(slab.reshape(-1, 3))
        shape = G.Mesh.Define(prim.GetStage(), prim.GetPath().AppendChild(f"convex_{count:02d}"))
        shape.CreateSubdivisionSchemeAttr().Set("none")
        shape.CreateVisibilityAttr().Set("invisible")
        shape.CreatePointsAttr().Set(points)
        shape.CreateFaceVertexCountsAttr().Set([3] * len(f))
        shape.CreateFaceVertexIndicesAttr().Set(f.ravel())
        shape.CreateExtentAttr().Set([tuple(points.min(0).tolist()), tuple(points.max(0).tolist())])
        p = shape.GetPrim()
        P.CollisionAPI.Apply(p)
        P.MeshCollisionAPI.Apply(p).CreateApproximationAttr().Set("convexHull")
        X.PhysxConvexHullCollisionAPI.Apply(p).CreateHullVertexLimitAttr().Set(255)
        col = X.PhysxCollisionAPI.Apply(p)
        col.CreateRestOffsetAttr().Set(rest)
        col.CreateContactOffsetAttr().Set(margin)
        UsdShade.MaterialBindingAPI.Apply(p)
        p.CreateRelationship("material:binding:physics", False).SetTargets(material)
        count += 1
    if not count:
        raise ValueError(f"Missing convex geometry on {prim.GetPath()}")
    return count


def _set_body(prim, body, frame, world):
    from pxr import UsdPhysics as P, PhysxSchema as X, Gf

    _pose(prim, world @ frame)
    P.RigidBodyAPI.Apply(prim).CreateKinematicEnabledAttr().Set(False)
    inertia = body.find("inertial")
    mass = P.MassAPI.Apply(prim)
    mass.CreateMassAttr().Set(float(inertia.get("mass")))
    com = np.linalg.inv(frame) @ yam.node(inertia)
    mass.CreateCenterOfMassAttr().Set(_vec(com))
    mass.CreatePrincipalAxesAttr().Set(_quat(com))
    mass.CreateDiagonalInertiaAttr().Set(Gf.Vec3f(*yam.el(inertia, "diaginertia", "").tolist()))
    rigid = X.PhysxRigidBodyAPI.Apply(prim)
    rigid.CreateLinearDampingAttr().Set(0.)
    rigid.CreateAngularDampingAttr().Set(0.)
    return _colliders(prim, body.get("name").split("_")[1])


def _connect(joint, parent, child, anchor0, anchor1):
    if parent is not None:
        joint.CreateBody0Rel().SetTargets([parent.GetPath()])
    joint.CreateBody1Rel().SetTargets([child.GetPath()])
    joint.CreateLocalPos0Attr().Set(_vec(anchor0))
    joint.CreateLocalRot0Attr().Set(_quat(anchor0))
    joint.CreateLocalPos1Attr().Set(_vec(anchor1))
    joint.CreateLocalRot1Attr().Set(_quat(anchor1))
    joint.CreateCollisionEnabledAttr().Set(False)


def _drive(stage, path, xml, value, i, control):
    from pxr import UsdPhysics as P, PhysxSchema as X

    slide = xml.get("type") == "slide"
    kind = "linear" if slide else "angular"
    unit = 1.0 if slide else 180. / np.pi
    cls = P.PrismaticJoint if slide else P.RevoluteJoint
    joint = cls.Define(stage, path)
    joint.CreateAxisAttr().Set("X")
    lo, hi = yam.el(xml, "range", "")
    if slide and (lo != 0. or hi != TRAVEL):
        raise ValueError("Unexpected vendor slide range")
    joint.CreateLowerLimitAttr().Set(lo * unit)
    joint.CreateUpperLimitAttr().Set(hi * unit)
    drive = P.DriveAPI.Apply(joint.GetPrim(), kind)
    drive.CreateTypeAttr().Set("force")
    drive.CreateStiffnessAttr().Set(control.kp[i] / unit)
    drive.CreateDampingAttr().Set(control.kd[i] / unit)
    drive.CreateMaxForceAttr().Set(control.max_force[i])
    drive.CreateTargetPositionAttr().Set(value * unit)
    state = X.JointStateAPI.Apply(joint.GetPrim(), kind)
    state.CreatePositionAttr().Set(value * unit)
    state.CreateVelocityAttr().Set(0.)
    return joint


def author(stage, task, mount, q0, hz=600, control=Control()):
    """Instantiate both arms using only the public vendor tree."""
    from pxr import UsdGeom as G, UsdPhysics as P, PhysxSchema as X

    _substeps(hz)
    q = _q14(q0)
    mount = np.asarray(mount, dtype=float)
    if mount.shape != (2,4) or not np.isfinite(mount).all():
        raise ValueError("Two base fixtures in SI and degrees required")
    data = yam.XML.read_bytes()
    xml = ET.fromstring(b"<mujoco " + data.split(b"<mujoco ", 1)[1])
    pads = [f"D{i:02d}" for i in range(4)]
    files = {x.get('name'):(yam.XML.parent/x.get('file')).resolve() for x in xml.findall('.//asset/mesh')}
    names = {name: f"K{i:02d}" for i, name in enumerate(SHELLS, 4)}
    names.update({arm + "_tip_" + side: pads[2*j+k]
                  for j, arm in enumerate(SIDES) for k, side in enumerate(SIDES)})
    bases = []
    shape_counts = {}
    for j, side in enumerate(SIDES):
        body0 = xml.find(f'.//body[@name="{side}_base"]')
        base_world = yam.xf(mount[j,:3],Rotation.from_euler('z',mount[j,3],degrees=True).as_matrix())
        bases.append(base_world.tolist())
        anchor = P.FixedJoint.Define(stage, f"{ENV}/{side}_base_fixed")
        P.ArticulationRootAPI.Apply(anchor.GetPrim())
        art = X.PhysxArticulationAPI.Apply(anchor.GetPrim())
        art.CreateEnabledSelfCollisionsAttr().Set(False)
        art.CreateSolverPositionIterationCountAttr().Set(32)
        art.CreateSolverVelocityIterationCountAttr().Set(4)

        def build(body, parent, parent_world, parent_frame, parent_xml):
            name = body.get("name")
            link=G.Xform.Define(stage,f"{ENV}/{names[name]}")
            link.AddTranslateOp()
            link.AddOrientOp()
            prim=link.GetPrim()
            motion = np.eye(4)
            frame = yam.node(body.find("geom"))
            origin = yam.node(body)
            is_pad = "_tip_" in name
            axis_frame = np.eye(4)
            spec = body.find("joint")
            if spec is not None:
                i = int(spec.get("name").split("joint")[-1]) - 1
                value = q[7*j+min(i, 6)] * (TRAVEL if is_pad else 1.)
                axis = yam.el(spec, "axis", "0 0 1")
                axis_frame = _axis_frame(axis)
                if is_pad:
                    # The existing pad triangles are encoded relative to the
                    # TCP, with a 2.7 mm centre offset and 13 mm tip offset.
                    tcp = yam.node(parent_xml.find("site"))
                    frame = np.linalg.inv(origin) @ tcp @ yam.xf([(-1 if i == 6 else 1)*.0027, 0, -.013])
                    motion[:3, 3] = axis * value
                else:
                    motion[:3, :3] = Rotation.from_rotvec(axis * value).as_matrix()
                path = f"{ENV}/{spec.get('name')}"
                joint = _drive(stage, path, spec, value, i, control)
                if i == 7:
                    # MJCF equality joint7 == joint8. In PhysX,
                    # follower + gearing * reference + offset = 0.
                    # PhysxSchema accepts rotX/Y/Z instance tokens even on
                    # a prismatic joint, where the sole DOF is implicit.
                    # transX would silently leave the two slides uncoupled.
                    mimic = X.PhysxMimicJointAPI.Apply(joint.GetPrim(), "rotX")
                    mimic.CreateReferenceJointRel().SetTargets([f"{ENV}/{side}_joint7"])
                    mimic.CreateReferenceJointAxisAttr().Set("rotX")
                    mimic.CreateGearingAttr().Set(-1.)
                    mimic.CreateOffsetAttr().Set(0.)
            else:
                joint = P.FixedJoint.Define(stage, f"{ENV}/{name}_fixed")
            if parent is None:
                world = base_world
                _connect(joint, None, prim, world @ frame, np.eye(4))
            else:
                world = parent_world @ origin @ motion
                _connect(joint, parent, prim, np.linalg.inv(parent_frame) @ origin @ axis_frame,
                         np.linalg.inv(frame) @ axis_frame)
            geom=body.find("geom")
            source_mesh(prim,files[geom.get("mesh")],np.linalg.inv(frame) @ yam.node(geom),is_pad)
            shape_counts[names[name]] = _set_body(prim, body, frame, world)
            for child in body.findall("body"):
                if not child.get("name").startswith(side + "_"):
                    continue  # station-level camera and the opposite base
                build(child, prim, world, frame, body)

        build(body0, None, None, None, None)
    return {
        "task": int(task), "robot": "I2RT YAM station linear 4310 D405",
        "mjcf": str(yam.XML.relative_to(yam.ROOT)), "mjcf_sha256": sha256(data).hexdigest(),
        "hz": int(hz), "q0": q.tolist(), "bases": bases, "control": asdict(control),
        "links": names, "convex_pieces": shape_counts,
        "robot_rows": pads + [names[key] for key in SHELLS],
        "collision": {
            "method": "Convex partitions of unchanged I2RT triangle surfaces",
            "primary_cuts_mm": SECTIONS, "tip_face_y_cuts_mm": [-6.8, 6.8],
            "same_arm_self_collision": False,
            "opposite_arm_collision": True, "object_collision": True,
        },
        "motor_model": {
            "inputs": "Absolute 30 Hz actions. Linear interpolation over each sample interval.",
            "delay_substeps": round(control.delay_s * hz), "delayed": "hinges only",
            "gripper": "Two coupled force-limited slides. The bounded servo uses achieved gap and max force divided by stiffness.",
            "jaw_anti_windup": control.jaw_anti_windup,
            "feedforward": "Public YAM joint factors times simulated gravitational force, or a registered unity control.",
            "control": "Implicit PD, zero velocity reference. Combined motor force capped after gravity.",
            "trace": "target has 14 values after delay and slew. drive_setpoint has 16 SI values including scaled gravity / Kp.",
            "torque": "Projected solver reactions, six Nm and two N per arm. Includes constraint effects.",
        },
    }


class Controller:
    """Causal 30 Hz command transport and gripper actuator rate limit.

    At the end of each row's substeps the interpolator reaches that exact row.
    A FIFO applies the motor latency at the physics clock. The two physical slides
    share one signed opening per arm. Raw source rows are never clipped or edited.
    """

    def __init__(self, q0, hz=600, control=Control()):
        self.div = _substeps(hz)
        self.step = 0
        self.raw = _q14(q0).copy()
        self.target = self.raw.copy()
        self.before = self.raw.copy()
        self.slew = control.gripper_slew_per_s / hz
        self.lag = deque([self.raw] * round(control.delay_s * hz))

        self.bound = (control.max_force[6] / control.kp[6] / TRAVEL
                      if control.jaw_anti_windup else None)

    def advance(self, raw, measured=None):
        if self.step == 0:
            self.before = self.raw
            self.raw = _q14(raw).copy()
        elif not np.array_equal(self.raw, raw):
            raise ValueError("A raw command changed within a demonstration row")
        alpha = (self.step + 1) / self.div
        self.step = (self.step + 1) % self.div
        row = self.before + alpha * (self.raw - self.before)
        self.lag.append(row)
        next_target = self.lag.popleft().copy()
        # Hinge motors have transport delay. The two jaw servos instead have
        # a rate limit and receive the present interpolated gripper commands.
        for side,g in enumerate(GRIP):
            u=max(self.target[g]-self.slew, min(self.target[g]+self.slew, min(1.,max(0.,row[g]))))
            if self.bound is not None:
                if measured is None or not np.isfinite(measured[side]):
                    raise ValueError("A solved jaw reading is required for the bounded servo")
                # An effort-limited spring cannot realize a larger static compression.
                # Project only its internal reference, never a joint or the raw command.
                gap=min(1.,max(0.,float(measured[side])))
                u=max(gap-self.bound,min(gap+self.bound,u))
            next_target[g]=u
        self.target = next_target
        return next_target


def _channels(values):
    """Pack two sets of six hinges and two slides in native demonstration units."""
    q = np.empty((2, 7), dtype=values.dtype)
    q[:, :6] = values[:, :6]
    q[:, 6] = values[:, 6:].mean(axis=1) / TRAVEL
    return q.ravel()


def viscous_loss(gravity,speed):
    """Experimental J2 loss in Nm. Uses only the current solved state of each arm."""
    return -6.*min(1.,(float(gravity)/10.)**2)*float(speed)


class Driver:
    """Drive a pair of fixed-root articulations with one step per PhysX substep.

    Readback q and velocity use radians, normalized gap, and their time derivatives.
    fingers gives the four physical slide distances in metres. torque is the
    projected solver reaction in joint order (six Nm, two N per arm). robot
    gives world-space position and xyzw of the pad links followed by K04..K19.
    """

    def __init__(self, sv, task, q0, hz=600, control=Control(), loaded=False):
        self.loaded=loaded
        self.omega2=np.zeros(2,dtype='f')
        self.controller = Controller(q0, hz, control)
        self.arms = [sv.create_articulation_view(f"{ENV}/K{i}") for i in (14, 17)]
        self.index = np.array([0], dtype="u4")
        self.inverse_kp = np.asarray(control.gravity_factor, dtype="f") / np.asarray(control.kp, dtype="f")
        self.gravity = np.zeros((2, 8), dtype="f")
        self.setpoint = np.empty((2, 8), dtype="f")
        links = []
        for j, (side, arm) in enumerate(zip(SIDES, self.arms)):
            meta = arm.shared_metatype
            if arm.count != 1 or not meta.fixed_base or list(meta.dof_names) != [
                f"{side}_joint{i}" for i in range(1, 9)
            ]:
                raise RuntimeError(f"Task {task} has an invalid {side} YAM articulation")
            if not all(np.allclose(get(), expected) for get, expected in [
                (arm.get_dof_stiffnesses, control.kp),
                (arm.get_dof_dampings, control.kd),
                (arm.get_dof_max_forces, control.max_force)
            ]):
                raise RuntimeError("USD drives and controller model differ")
            self.setpoint[j] = arm.get_dof_position_targets()[0]
            links.extend(meta.link_names)
        pads = sorted(x for x in links if x.startswith("D"))
        order = pads + [f"K{i:02d}" for i in range(4, 20)]
        if sorted(links) != order or len(pads) != 4:
            raise RuntimeError(f"Unexpected arm links: {links}")
        self.order = [links.index(name) for name in order]

    def advance(self, action14):
        self.jaw_measured=np.array([np.mean(arm.get_dof_positions()[0,6:8],dtype=np.float64)/TRAVEL
                                    for arm in self.arms])
        target = self.controller.advance(action14,self.jaw_measured)
        for j, arm in enumerate(self.arms):
            self.setpoint[j, :6] = target[7*j:7*j+6]
            self.setpoint[j, 6:] = target[7*j+6] * TRAVEL
            # Fold feedforward gravity G(q) into the implicit spring:
            # clamp(Kp * (target - q) - Kd * dq + G(q), +/- effort_limit).
            # One force limit then bounds the combined motor effort.
            # The gravity vector is calculated by PhysX from simulated bodies.
            self.gravity[j] = arm.get_gravity_compensation_forces()[0]
            self.setpoint[j] += self.gravity[j] * self.inverse_kp
            if self.loaded:
                self.omega2[j]=arm.get_dof_velocities()[0,1]
                loss=viscous_loss(self.gravity[j,1],self.omega2[j])
                self.setpoint[j,1]+=loss/80.
            arm.set_dof_position_targets(self.setpoint[j:j+1], self.index)

    def read(self):
        pos = np.vstack([arm.get_dof_positions() for arm in self.arms])
        vel = np.vstack([arm.get_dof_velocities() for arm in self.arms])
        reaction = np.vstack([arm.get_dof_projected_joint_forces() for arm in self.arms])
        poses = np.vstack([arm.get_link_transforms()[0] for arm in self.arms])
        return {
            "q": _channels(pos), "velocity": _channels(vel),
            "fingers": pos[:, 6:].ravel().copy(), "torque": reaction.ravel(),
            "target": self.controller.target.astype("f"),
            "drive_setpoint": self.setpoint.flatten(),
            "gravity": self.gravity.flatten(),
            "motor_command": self.controller.raw.astype("f"),
            "robot": poses[self.order],
        }

