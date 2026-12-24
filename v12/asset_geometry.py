"""Deterministic collision envelope audit. All object-local coordinates are mm."""
from functools import lru_cache
from itertools import product
import hashlib

import numpy as np
from scipy.spatial import ConvexHull

from experiments.surface import Surface

# Engineering screen, not estimates of robot/camera accuracy. These apply to
# every source in each class, independently of the success of any demonstration.
LIMITS = {
    "prop": dict(face_mm=2., p95_mm=2., extra_fraction=.08, missing_fraction=.08),
    "finger": dict(face_mm=.5, p95_mm=.5, extra_fraction=.04, missing_fraction=.04),
    "primitive": dict(face_mm=.01, p95_mm=.01, extra_fraction=.002, missing_fraction=.002)
}
COOK_MM = .50
PAD_COOK_MM = .25
GRID = 72


def box(center, size, angle=0.):
    v = np.array(list(product([-.5, .5], repeat=3))) * np.array(size)
    c, s = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
    return v @ np.array([[c, s, 0.], [-s, c, 0.], [0., 0., 1.]]) + center


def bounds(v):
    return np.array([v.min(0), v.max(0)])


def table():
    # Reproduces the station panels, independently of their USD transforms.
    return [box([s*298.5, 0., 10.5], [596.005, 610., 14.]) for s in (-1, 1)]


def surface(solids):
    return np.concatenate([v[ConvexHull(v).simplices] for v in solids])


def source_info(tri):
    tri = np.ascontiguousarray(tri, dtype="<f8")
    if tri.ndim != 3 or tri.shape[1:] != (3, 3) or len(tri) < 4 or not np.isfinite(tri).all():
        raise ValueError("Invalid source triangles")
    aabb = bounds(tri.reshape(-1, 3))
    if np.any(np.ptp(aabb, 0) <= .01):
        raise ValueError("Degenerate reference")
    return _source_info(tri.tobytes())


@lru_cache(maxsize=48)
def _source_info(data):
    tri = np.frombuffer(data, dtype="<f8").reshape(-1, 3, 3)
    v, idx = np.unique(tri.reshape(-1, 3), axis=0, return_inverse=True)
    t = idx.reshape(-1, 3)
    aabb = bounds(v)
    # No invented physical volume for open, degenerate or inconsistent soups.
    p, q = t.ravel(), np.roll(t, 1, axis=1).ravel()
    edges = p*len(v)+q
    oriented = bool(np.array_equal(np.sort(edges), np.sort(q*len(v)+p))
                    and len(np.unique(edges)) == len(edges) and (p != q).all())
    a, b, c = tri.transpose(1, 0, 2)
    vol = abs(np.einsum("ij,ij->", a, np.cross(b, c)))/6000. if oriented else None
    return dict(triangles=len(t), geometry_sha256=hashlib.sha256(data).hexdigest(),
                bounds_mm=aabb.tolist(), dimensions_mm=np.ptp(aabb, 0).tolist(),
                closed_oriented_edges=oriented, signed_mesh_abs_cm3=vol,
                convex_envelope_cm3=ConvexHull(v).volume/1000.)


def _raster(tri, axis, canvas, n):
    """For each center ray, return first and last surface intersection.

    There is no ray fill across silhouette holes. A side aperture or a cavity
    may still be occluded in all three projections, hence separate probes.
    """
    coords = [(axis+1)%3, (axis+2)%3, axis]
    scale = n/(canvas[1]-canvas[0])
    m = tri[:, :, coords].copy()
    m[:, :, :2] = (m[:, :, :2]-canvas[0, coords[:2]])*scale[coords[:2]]-.5
    low = np.maximum(np.ceil(m[:, :, :2].min(1)-1e-7).astype(int), 0)
    high = np.minimum(np.floor(m[:, :, :2].max(1)+1e-7).astype(int), n-1)
    width, height = np.maximum(0, high-low+1).T
    count = width*height
    lo = np.full(n*n, np.inf)
    hi = -lo.copy()
    # Chunk the candidate rays to bound memory even with long sliver faces.
    stops = np.cumsum(count)
    first = 0
    while first < len(m):
        last = np.searchsorted(stops, stops[first]+180000, "right")
        ids = np.repeat(np.arange(first, last), count[first:last])
        first = last
        if not len(ids):
            continue
        off = np.arange(len(ids)) + stops[ids[0]]-count[ids[0]] - (stops[ids]-count[ids])
        x = low[ids, 0]+off%width[ids]
        y = low[ids, 1]+off//width[ids]
        a, b, c = m[ids].transpose(1, 2, 0)
        u, v = b-a, c-a
        det = u[0]*v[1]-v[0]*u[1]
        dx, dy = x-a[0], y-a[1]
        ok = np.abs(det) > 1.e-10
        det[~ok] = 1.
        r = (v[1]*dx-v[0]*dy)/det
        s = (u[0]*dy-u[1]*dx)/det
        ok &= (r >= -1e-8) & (s >= -1e-8) & (r+s <= 1.+1e-8)
        z = (a[2]+r*u[2]+s*v[2])[ok]
        index = (x+y*n)[ok]
        np.minimum.at(lo, index, z)
        np.maximum.at(hi, index, z)
    return lo, hi


def _witnesses(canvas, axis, n, lo, hi):
    ids = np.flatnonzero(np.isfinite(lo))
    if not len(ids):
        return np.empty((0, 3))
    ids = ids[np.linspace(0, len(ids)-1, min(120, len(ids))).astype(int)]
    xyz = np.zeros((len(ids), 3))
    for k, z in zip(((axis+1)%3, (axis+2)%3), (ids % n, ids // n)):
        xyz[:, k] = canvas[0,k]+(z+.5)*(canvas[1,k]-canvas[0,k])/n
    result = np.vstack([xyz, xyz])
    result[:, axis] = np.r_[lo[ids], hi[ids]]
    return result


def compare(ref, solids, kind, n=GRID):
    # Rounding at one nanometre removes only numerics from the scene-to-body
    # inverse transform. Reuse audits for identical hull sets across trials.
    blobs = tuple(np.round(v, 6).astype("<f8").tobytes() for v in solids)
    return _compare(np.ascontiguousarray(ref, dtype="<f8").tobytes(), blobs, kind, n)


@lru_cache(maxsize=64)
def _compare(source, parts, kind, n):
    """Evaluate all six support faces, full silhouettes and sampled outer skins.

    The per-axis swept volumes are integrals of (last - first) hit. They are
    envelope measures, never the volume of physical material inside the shell.
    """
    ref = np.frombuffer(source, dtype="<f8").reshape(-1, 3, 3)
    solids = [np.frombuffer(p, dtype="<f8").reshape(-1, 3) for p in parts]
    values = np.vstack(solids)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite collider")
    a, b = bounds(ref.reshape(-1, 3)), bounds(values)
    canvas = bounds(np.vstack((a, b)))
    face = np.max(abs(a-b))
    other = surface(solids)
    rows = {}
    bad = []
    limit = LIMITS[kind]
    if face > limit["face_mm"]:
        bad.append("face_mm")
    src_pts, col_pts = [], []
    for axis, name in enumerate("xyz"):
        u, v = _raster(ref, axis, canvas, n)
        x, y = _raster(other, axis, canvas, n)
        src_pts.append(_witnesses(canvas, axis, n, u, v))
        col_pts.append(_witnesses(canvas, axis, n, x, y))
        orig, proxy = np.isfinite(u), np.isfinite(x)
        both = orig & proxy
        area_mm2 = np.prod(np.delete(np.ptp(canvas, 0), axis)/n)
        offsets = np.r_[u[both]-x[both], y[both]-v[both]]
        extra = (proxy & ~orig).sum()/max(1, orig.sum())
        missing = (orig & ~proxy).sum()/max(1, orig.sum())
        rows[name] = dict(
            reference_rays=int(orig.sum()), common_rays=int(both.sum()),
            source_envelope_cm3=(v[orig]-u[orig]).sum()*area_mm2/1000.,
            collider_envelope_cm3=(y[proxy]-x[proxy]).sum()*area_mm2/1000.,
            extra_fraction=extra, missing_fraction=missing,
            ray_depth_p95_mm=np.percentile(abs(offsets), 95) if len(offsets) else None,
            max_excess_mm=max(0., offsets.max()) if len(offsets) else None,
            max_deficit_mm=max(0., -offsets.min()) if len(offsets) else None)
        a_vol = rows[name]["source_envelope_cm3"]
        b_vol = rows[name]["collider_envelope_cm3"]
        rows[name]["envelope_delta_fraction"] = b_vol/a_vol-1. if a_vol > 0. else None
        for field in ("extra_fraction", "missing_fraction"):
            value = rows[name][field]
            if value is None or value > limit[field]:
                bad.append(name+"."+field)
    surface_error = {}
    # The depth difference of a grazing ray is not a distance to the surface.
    # Evaluate Euclidean point-to-triangle witnesses in both directions.
    for field, samples, destination in [
            ("collider_to_source", col_pts, ref), ("source_to_collider", src_pts, other)]:
        points = np.concatenate(samples)
        distances = Surface(destination).distance(points)
        surface_error[field] = dict(witnesses=len(points),
            p95_mm=np.percentile(distances, 95) if len(points) else None,
            max_mm=distances.max() if len(points) else None)
        if not len(points) or surface_error[field]["p95_mm"] > limit["p95_mm"]:
            bad.append(field+".p95_mm")
    info = dict(face_mm=face, surface_error=surface_error, collider_bounds_mm=b, collider_dimensions_mm=np.ptp(b, 0),
                hull_volume_sum_cm3=sum(ConvexHull(v).volume for v in solids)/1000.,
                hull_count=len(solids), rays_per_axis=n*n, projections=rows, limits=limit)
    return info, bad


def support_error(before, after):
    # Include all axial directions and the hull facets. This checks sampled
    # support offsets, not the exact Euclidean Hausdorff distance.
    axes = np.vstack([np.eye(3), -np.eye(3), ConvexHull(before).equations[:, :3],
                      ConvexHull(after).equations[:, :3]])
    d = (after @ axes.T).max(0)-(before @ axes.T).max(0)
    return float(abs(d).max())


def openings(name, solids):
    """Interior clearance probes in SDK-local air, away from outer wall bevels."""
    if name.endswith("_mug"):
        # A 6 mm peg must clear the interior of the handle and the cup is open.
        probes = {"handle": [[x, y, z] for x in (49., 52., 55.) for y in (-4., 0., 4.)
                             for z in (45., 50., 55.)],
                  "cavity": [[x, y, z] for x in (-15., 0., 15.) for y in (-15., 0., 15.)
                             for z in (25., 60., 92.)]}
    elif name.endswith("_bin"):
        probes = {"interior": list(product((-80., 0., 80.), (-35., 0., 35.), (12., 60., 100.)))}
    else:
        return {}
    equations = [ConvexHull(v).equations for v in solids]
    result = {}
    for key, xyz in probes.items():
        occupied = np.zeros(len(xyz), bool)
        for eq in equations:
            occupied |= (np.array(xyz)@eq[:, :3].T+eq[:, 3] <= 1.e-6).all(1)
        result[key] = dict(probes=len(xyz), blocked=int(occupied.sum()))
    return result


def pad_face(reference, solids, side, n=96):
    """Signed closing-face depth on the distal 17.5 mm of a YAM finger.

    Positive error means intrusion into the jaw opening. Report separately
    from errors at the mounting rack or the external back of the finger.
    """
    canvas = bounds(np.vstack([reference.reshape(-1, 3), *solids]))
    canvas[:, 2] = [-4.5, 13.]
    ref = _raster(reference, 0, canvas, n)[1 if side == 0 else 0]
    sim = _raster(surface(solids), 0, canvas, n)[1 if side == 0 else 0]
    valid = np.isfinite(ref) & np.isfinite(sim)
    if not np.any(valid):
        raise ValueError("No overlapping pad contact surface")
    dif = (sim[valid]-ref[valid])*(1. if side == 0 else -1.)
    return dict(common_rays=int(valid.sum()), p95_abs_mm=np.percentile(abs(dif), 95),
                median_inward_mm=np.median(dif), max_inward_mm=max(0., dif.max()),
                max_outward_mm=max(0., -dif.min()), p95_limit_mm=LIMITS["finger"]["p95_mm"])
