"""Read back collision geometry and body constraints from the constructed USD."""
import numpy as np


def audit(path, case, spec=None):
    from pxr import Usd, UsdGeom, UsdPhysics as P
    stage = Usd.Stage.Open(str(path))
    root = "/World/E000/"
    press = case.startswith("17-")
    watch = case.startswith("39-")
    if not (press or watch):
        raise ValueError("Use this audit only for the press and watch adapters")
    counts = ([1]*6+[11]*4+(spec or {}).get("digit_colliders",[2,6]) if press else
              [1]*5+[None]*3+[9]*3+[11]*4+([1]*7+[2])*3)
    bodies = [stage.GetPrimAtPath(root+f"D{i:02d}") for i in range(len(counts))]

    def intended_body(body, idx):
        if not body or not body.HasAPI(P.RigidBodyAPI):
            return False
        api = P.RigidBodyAPI(body)
        return (api.GetRigidBodyEnabledAttr().Get() and bool(api.GetKinematicEnabledAttr().Get()) == (tools <= idx < tools+4)
                and not any(a.GetNumTimeSamples() for a in body.GetAttributes()
                            if a.GetName().startswith("xformOp:")))

    def shapes(body):
        return [p for p in body.GetChildren() if p.HasAPI(P.CollisionAPI)
                and P.CollisionAPI(p).GetCollisionEnabledAttr().Get()] if body else []

    floor = stage.GetPrimAtPath(root+"Floor")
    tools = 11 if watch else 6
    # The four finger collision bodies are kinematic in strict replay.
    expected = {}
    if press:
        expected.update({f"Slider{i}": [f"D{i:02d}", f"D{i+3:02d}"] for i in range(3)})
    elif watch:
        for k in range(15, 39):
            left = 5+(k-15)//8 if (k-15)%8 in (0, 5) else k-1
            expected[f"Bend{k}"] = [f"D{left:02d}", f"D{k:02d}"]
    joints = [j for j in stage.Traverse() if j.IsA(P.Joint)]
    topology = {j.GetName(): [str(t) for k in [0, 1]
                for t in j.GetRelationship(f"physics:body{k}").GetTargets()] for j in joints}
    out = dict(dynamic_bodies=all(intended_body(b,i) for i,b in enumerate(bodies)),
               active_colliders=all(len(shapes(b)) == n if n is not None else len(shapes(b)) > 0
                                    for b,n in zip(bodies,counts)),
               static_table=bool(shapes(floor)) and not floor.HasAPI(P.RigidBodyAPI),
               joint_topology=len(joints) == len(expected)
               and topology == {k: [root+x for x in v] for k, v in expected.items()}
               and all(P.Joint(j).GetJointEnabledAttr().Get() for j in joints))
    if press:
        for i in range(3):
            j = P.PrismaticJoint.Get(stage, root+f"Slider{i}")
            ok = (bool(j) and j.GetAxisAttr().Get() == "Z" and j.GetUpperLimitAttr().Get() == 0
                  and bool(P.DriveAPI.Get(j.GetPrim(), "linear")))
            out["joint_topology"] &= ok
            if ok:
                out[f"slider_{i}_mm"] = -1000*j.GetLowerLimitAttr().Get()
        for i, body in enumerate(bodies[:6]):
            if shapes(body):
                mesh = shapes(body)[0]
                pts = np.asarray(mesh.GetAttribute("points").Get(), float)*1000
                out[f"body_{i}_extent_mm"] = np.ptp(pts, axis=0)
                out["active_colliders"] &= not UsdGeom.Xformable(mesh).GetOrderedXformOps()
    elif watch:
        out["passive_band_axes"] = all(
            hinge.GetAxisAttr().Get() == "Y" and hinge.GetLowerLimitAttr().Get() < 0
            and hinge.GetUpperLimitAttr().Get() > 0
            for hinge in [P.RevoluteJoint.Get(stage, root+f"Bend{i}") for i in range(15,39)]
            if hinge) and sum(j.IsA(P.RevoluteJoint) for j in joints) == 24
    return out
