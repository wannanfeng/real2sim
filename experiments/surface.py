"""Distances in millimetres. Degenerate faces contribute their edges only."""
import numpy as np
from scipy.spatial import cKDTree


def dot(u, v):
    return np.einsum("ij,ij->i", u, v)


def point_faces(p, tri):
    """Vectorized squared distances between corresponding points and triangles."""
    a, b, c = tri.transpose(1, 0, 2)
    normal = np.cross(b-a, c-a)
    size = dot(normal, normal)
    inside = size > 1e-20
    best = np.full(len(p), np.inf)
    for s, t in ((a, b), (b, c), (c, a)):
        d, u = t-s, p-s
        inside &= dot(np.cross(d, u), normal) >= -1e-14
        delta = u - d*np.clip(dot(u, d)/np.maximum(dot(d, d), 1e-24), 0., 1.)[:, None]
        best = np.minimum(best, dot(delta, delta))
    best[inside] = dot(p-a, normal)[inside]**2 / size[inside]
    return best


class Surface:
    """Exact point-to-triangle queries with conservative sphere pruning."""
    def __init__(self, triangles):
        t = np.asarray(triangles, float)
        if t.ndim != 3 or t.shape[1:] != (3, 3) or not len(t) or not np.isfinite(t).all():
            raise ValueError("Invalid triangle surface")
        self.tree = cKDTree(t.reshape(-1, 3))
        c = t.mean(axis=1)
        r = np.linalg.norm(t-c[:, None, :], axis=-1).max(1)
        bins = np.ceil(np.log2(np.maximum(.125, r)))
        self.groups = [(cKDTree(c[bins == b]), t[bins == b], r[bins == b].max())
                       for b in np.unique(bins)]

    def distance(self, points):
        p = np.asarray(points, float).reshape(-1, 3)
        out = self.tree.query(p)[0]**2
        for tree, tri, radius in self.groups:
            for start in range(0, len(p), 128):
                x = p[start:start+128]
                near = tree.query_ball_point(x, np.sqrt(out[start:start+len(x)])+radius+1e-8)
                ids = np.repeat(np.arange(len(x)), list(map(len, near)))
                if len(ids):
                    faces = np.concatenate(near).astype(int)
                    np.minimum.at(out, ids+start, point_faces(x[ids], tri[faces]))
        return np.sqrt(out)


def local(points_mm, poses):
    from scipy.spatial.transform import Rotation
    return Rotation.from_quat(poses[:, 3:]).inv().apply(points_mm-poses[:, :3]*1000)


def side_envelopes(triangles, x, z):
    """Trace parallel lines through both sides of a triangulated solid."""
    lo, hi = np.full(x.shape, np.inf), np.full(x.shape, -np.inf)
    for a, b, c in triangles:
        v, w = b-a, c-a
        det = v[0]*w[2]-v[2]*w[0]
        if abs(det) < 1e-12:
            continue
        dx, dz = x-a[0], z-a[2]
        s = (dx*w[2]-dz*w[0])/det
        t = (dz*v[0]-dx*v[2])/det
        inside = (s>=-1e-8) & (t>=-1e-8) & (s+t<=1+1e-8)
        y = a[1]+s*v[1]+t*w[1]
        np.minimum(lo, y, out=lo, where=inside)
        np.maximum(hi, y, out=hi, where=inside)
    return -lo, hi


def section_error(visual, collision, x, z):
    ref = side_envelopes(visual, x, z)
    proxy = side_envelopes(collision, x, z)
    sides = {}
    for name, a, b in zip(("negative_y", "positive_y"), ref, proxy):
        ok = np.isfinite(a) & np.isfinite(b)
        err = b[ok]-a[ok]
        sides[name] = dict(samples=int(ok.sum()), total=x.size,
                           coverage=ok.sum()/max(1,np.isfinite(a).sum()),
                           phantom_rays=int((~np.isfinite(a) & np.isfinite(b)).sum()),
                           over_1mm=float(np.mean(err>1)) if len(err) else None,
                           excess_p95_mm=np.percentile(np.maximum(err,0.),95) if len(err) else None,
                           deficit_p95_mm=np.percentile(np.maximum(-err,0.),95) if len(err) else None,
                           excess_max_mm=np.maximum(err,0.).max() if len(err) else None)
    return sides
