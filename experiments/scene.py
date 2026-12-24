"""Read back collision geometry and body constraints from the constructed USD."""
import numpy as np


def audit(path, case, spec=None):
    from pxr import Usd, UsdGeom, UsdPhysics as P
    stage = Usd.Stage.Open(str(path))
    root = "/World/E000/"
    press = case.startswith("17-")
    watch, cover = case.startswith("39-"), case == "13-130"
    counts = ([1]*6+[11]*4+(spec or {}).get("digit_colliders", [2, 6]) if press else [118, 4]+[1]*16+[4]+[11]*4)
    if watch:
        counts = [1]*5+[None]*3+[9]*3+[11]*4+([1]*7+[2])*3
    if cover:
        counts = [73]*3+[1]*3+[11]*4
    bodies = [stage.GetPrimAtPath(root+f"D{i:02d}") for i in range(len(counts))]

    def mobile(body):
        if not body or not body.HasAPI(P.RigidBodyAPI):
            return False
        api = P.RigidBodyAPI(body)
        return (api.GetRigidBodyEnabledAttr().Get() and not api.GetKinematicEnabledAttr().Get()
                and not any(a.GetNumTimeSamples() for a in body.GetAttributes()
                            if a.GetName().startswith("xformOp:")))

    def shapes(body):
        return [p for p in body.GetChildren() if p.HasAPI(P.CollisionAPI)
                and P.CollisionAPI(p).GetCollisionEnabledAttr().Get()] if body else []

    floor = stage.GetPrimAtPath(root+"Floor")
    tools = 11 if watch else 6 if press or cover else 19
    expected = {f"Wrist{i}": [f"K{i:02d}", f"D{tools+i:02d}"] for i in range(4)}
    if press:
        expected.update({f"Slider{i}": [f"D{i:02d}", f"D{i+3:02d}"] for i in range(3)})
    elif watch:
        for k in range(15, 39):
            left = 5+(k-15)//8 if (k-15)%8 in (0, 5) else k-1
            expected[f"Bend{k}"] = [f"D{left:02d}", f"D{k:02d}"]
    elif not cover:
        expected.update({f"Bend{i:02d}": [f"D{0 if i==2 else i-1:02d}", f"D{i:02d}"]
                         for i in range(2, 19)})
    joints = [j for j in stage.Traverse() if j.IsA(P.Joint)]
    topology = {j.GetName(): [str(t) for k in [0, 1]
                for t in j.GetRelationship(f"physics:body{k}").GetTargets()] for j in joints}
    out = dict(dynamic_bodies=all(map(mobile, bodies)),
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
    elif cover:
        out["block_size_ok"] = all(len(shapes(b)) == 1 and
            np.allclose(np.asarray(shapes(b)[0].GetAttribute("xformOp:scale").Get())*1000,20.,atol=.01)
            for b in bodies[3:6])
    else:
        from liner20 import geometry
        parts = {p.GetCustomDataByKey("surface"): p for b in bodies[:2] for p in shapes(b)
                 if p.GetCustomDataByKey("surface")}
        out.update(socket_walls=sum(k.startswith("wall_") for k in parts),
                   leaves=sum(k.startswith("leaf_") for k in parts),
                   seat_plane="seat_plane" in parts, slot_entries_mm_ok=True)
        for sign in (-1, 1):
            key = f"blade_{sign}"
            if key in parts:
                out[key+"_mm"] = np.asarray(parts[key].GetAttribute("xformOp:scale").Get())*1000.
        for pair in geometry():
            for slot in pair:
                for z, layer in [(14.1, "wall"), (15., "entry")]:
                    for i in range(4):
                        key = f"wall_{slot['id']}_{slot['side']}_{i}"
                        if key not in parts:
                            out["slot_entries_mm_ok"] = False
                            continue
                        points = np.asarray(parts[key].GetAttribute("points").Get(), float)*1000
                        edge = points[np.isclose(points[:, 2], z), i//2]
                        target = slot[layer][[0, 2, 1, 3][i]]
                        if not len(edge) or abs((edge.min() if i % 2 else edge.max())-target) > .01:
                            out["slot_entries_mm_ok"] = False
    return out
