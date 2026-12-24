"""Finite cook budget for a YAM fingertip, using only original contact vertices."""
from functools import lru_cache
import numpy as np
from scipy.spatial import ConvexHull
from .case_parts import indexed_hull, preserve_inertia


def reduce_points(points_mm, limit=64, tol=.025):
    """Grow an inscribed convex hull at the worst signed support-plane error.

    Each point is an original vertex. The maximum residual is measured over all
    original points and all outward unit planes of the reduced convex hull.
    """
    p=np.asarray(points_mm, float)
    anchors=set(np.r_[np.argmax(p,axis=0), np.argmin(p,axis=0)].tolist())
    while True:
        points=p[sorted(anchors)]
        h=ConvexHull(points)
        residual=np.max(p@h.equations[:,:3].T+h.equations[:,3], axis=1)
        if residual.max() <= tol or len(anchors)>=limit:
            return points, float(residual.max())
        anchors.add(int(residual.argmax()))


@lru_cache(None)
def contact_parts(limit=64):
    from arm21 import fingers21
    out=[]
    for pieces in fingers21():
        original=pieces[0][0].astype(float)*1000.
        points,err=reduce_points(original, limit=limit)
        if err>.16:
            raise RuntimeError(f"Fingertip insufficiently resolved ({err:.3f} mm)")
        out.append([indexed_hull(points), *pieces[1:]])
    return out


def install(E, inertia, limit=64):
    """Keep the original stiffness, inertia, contacts, shape count and mesh scale."""
    pieces = contact_parts(limit)
    E.fingers21 = lambda: pieces
    base = E.Shape

    class SourceTips(base):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            for i in range(11,15):
                body = self.st.GetPrimAtPath(self.prefix+f"D{i:02d}")
                # Recorded float32 tensors can be asymmetric below 3e-12 kg m².
                M = E.Rot.from_quat(inertia["com"][i][3:]).as_matrix()
                I = np.asarray(inertia["inertia"][i]).reshape(3,3)
                d = M.T @ I @ M
                if np.max(np.abs(d-np.diag(np.diag(d))))>1.e-11:
                    raise ValueError("Unexpected tip inertia frame")
                fitted = dict(inertia)
                fitted["inertia"] = {i: M @ np.diag(np.diag(d)) @ M.T}
                preserve_inertia(E.P.MassAPI(body), fitted, E, i)
                shape = next(t for t in body.GetChildren() if t.HasAPI(E.P.CollisionAPI))
                E.X.PhysxConvexHullCollisionAPI.Apply(shape).CreateHullVertexLimitAttr(255)
                shape.SetCustomDataByKey("sourceVertexBudget", limit)
    E.Shape = SourceTips
    E.Batch.lane_type=SourceTips
