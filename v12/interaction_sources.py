"""Decode the independent solver logs into end-of-substep contacts in SI-derived mm.
Source names, sweeps and task semantics live here. No fit parameters are chosen here.
"""
from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from experiments.io import load
from v11 import strict


def rotation(x):
    return Rotation.from_quat(x[..., 3:].reshape(-1, 4)).as_matrix().reshape(*x.shape[:-1], 3, 3)


def clearance(pose, vertices_mm, plane_mm):
    """Lowest physical point above the table. Taking a hull preserves support values."""
    v = np.asarray(vertices_mm, float)
    if len(v) > 64:
        v = v[ConvexHull(v).vertices]
    upright = rotation(pose)[:, 2]
    offset = np.concatenate([np.min(row @ v.T, axis=1) for row in np.array_split(upright, 24)])
    return pose[:, 2]*1000 + offset - plane_mm


@dataclass
class Trace:
    p: np.ndarray
    q: np.ndarray
    effort: np.ndarray
    sub: int
    first_pad: int
    plane: float
    impulses: np.ndarray | None

    def window(self, a, b):
        # Recorded frame n collects the physical intervals ending in (n-1,n].
        if not 0 <= a <= b < len(self.q):
            raise ValueError("Invalid or missing source window")
        return slice(max(0, (a-1)*self.sub+1), b*self.sub+1)

    def aperture(self, hand):
        return self.q[:, 7*hand+6]*93.9  # YAM nominal travel, not measured fingertip distance


def trace(task, case, env, run):
    if (run/"environment.json").is_file() and env != load(run/"environment.json"):
        raise ValueError("Interaction plane or scene does not match the registered environment")
    if not np.isfinite(env["table_mm"]):
        raise ValueError("Missing physical support height")
    rate, bodies, pad = strict.STEPS[task], strict.BODIES[task], strict.FINGERS[task]
    q = strict.source(case["obs"])
    with (np.load(case["obs"], allow_pickle=False) as obs,
          np.load(run/"states.npz", allow_pickle=False) as states,
          np.load(run/"substeps.npz", allow_pickle=False) as sub):
        e = obs["e"]
        p = sub["pose"].astype(float)
        imp = None if task == 39 else sub["imp"]
        n = (len(q)-1)*rate+1
        if (p.shape != (n, bodies, 7) or not np.isfinite(p).all()
                or not np.allclose(np.linalg.norm(p[:, :, 3:], axis=2), 1, atol=2e-5)
                or not np.array_equal(q, states["q"]) or not np.array_equal(q[1:], states["commands"])
                or not np.array_equal(p[::rate], states["pose"])
                or e.shape != q.shape or not np.isfinite(e).all()
                or not np.allclose(sub["t"], np.arange(n)/(30*rate), atol=1e-6, rtol=0)):
            raise ValueError("Replay, measured state, load or substep clock mismatch")
        if imp is not None and (imp.shape != (n, bodies+2, bodies+2) or not np.isfinite(imp).all()
                                or (imp < 0).any() or not np.array_equal(imp, imp.swapaxes(1, 2))):
            raise ValueError("Invalid solver impulse matrix")
    return Trace(p, q, e, rate, pad, float(env["table_mm"]), imp)


@dataclass
class Contacts:
    # step, pad, actual member, impulse (Ns), xyz (mm), separation (mm), normal xyz
    records: np.ndarray
    parts: np.ndarray
    owners: np.ndarray
    detail: str

    def target(self, item, pad):
        mask = (self.owners == item) & np.isin(self.records[:, 1], [pad, pad+1])
        return self.records[mask], self.parts[mask]


def mug_logs(trace, run):
    with np.load(run/"substeps.npz", allow_pickle=False) as sub:
        pts = sub["points"]
    cfg = load(run/"config.json")["parts"]
    if pts.shape[1] != 8 or not np.isfinite(pts).all() or (pts[:, :3] != np.floor(pts[:, :3])).any():
        raise ValueError("Invalid mug contact log")
    body = np.asarray([i for i, _ in cfg])
    names = np.asarray([s for _, s in cfg])
    ids = pts[:, 1:3].astype(int)
    if ((ids < 0).any() or (ids >= len(body)).any() or (pts[:, 0] < 1).any()
            or (pts[:, 0] >= len(trace.p)).any() or (pts[:, 3] <= 0).any()):
        raise ValueError("Invalid mug contact index or weight")
    i, j = ids.T
    lo, hi = np.where(body[i] < body[j], i, j), np.where(body[i] < body[j], j, i)
    a, b = body[lo], body[hi]
    keep = (a < 3) & (b >= 3) & (b < 7)
    x = pts[keep].astype(float)
    impulse = np.zeros((len(trace.p), 3, 4))
    np.add.at(impulse, (x[:, 0].astype(int), a[keep], b[keep]-3), x[:, 3])
    if not np.allclose(impulse, trace.impulses[:, :3, 3:7], atol=1e-7, rtol=1e-5):
        raise ValueError("Incomplete mug contact witnesses")
    records = np.c_[x[:, 0], b[keep], a[keep], x[:, 3], x[:, 5:8]*1000, x[:, 4]*1000, np.zeros((len(x), 3))]
    names_by_shape = np.array([s.split("_")[0] for s in names])
    contacts = Contacts(records, names_by_shape[lo[keep]], a[keep], "Substep contact points without normals")
    # Cup-to-tree evidence. A recent contact on the correct peg after threading is required.
    supports = {}
    for cup, peg in [(1, 1), (2, 5)]:
        pair = (a == 0) & (b == cup)
        disk = pair & (lo == cfg.index([0, "base"]))
        witness = pair & (lo == cfg.index([0, f"peg_{peg}"])) & (names_by_shape[hi] == "handle")
        supports[cup] = (pts[disk, 0].astype(int), pts[witness, 0].astype(int))
    return contacts, supports


def watch_logs(trace, run):
    from experiments.watch import read_contacts

    n = len(trace.q)
    counted = read_contacts(run/"contacts.csv", n)
    raw = read_contacts(run/"pad_points.csv", n, True)
    if len(raw) and not np.allclose(np.linalg.norm(raw[:, 8:], axis=1), 1., atol=.002):
        raise ValueError("Invalid contact normals")
    # Use point witnesses for the three cases and bands. The remaining labels
    # have only a shape-pair impulse and the impulse-weighted contact centroid.
    watched = [5, 6, 7, *range(15, 39)]
    rows = np.concatenate([counted[~np.isin(counted[:, 2], watched)], raw])
    if np.any((rows[:, 2] < 0) | (rows[:, 2] >= 39)):
        raise ValueError("Invalid object ID")
    with np.load(run/"hits.npz", allow_pickle=False) as z:
        hits = z["imp"]
    sums = np.zeros((n, 4, 39))
    frame = rows[:, 0].astype(int)//trace.sub+1
    np.add.at(sums, (frame, rows[:, 1].astype(int)-11, rows[:, 2].astype(int)), rows[:, 3])
    targets = list(range(11))+list(range(15, 39))
    if hits.shape != (n, 41, 41) or not np.allclose(sums[:, :, targets], hits[:, 11:15, :39][:, :, targets],
                                                    atol=5e-5, rtol=1e-4):
        raise ValueError("Point and shape contact logs disagree with independent impulse totals")
    rows[:, 0] += 1  # read_contacts indexes the pre-step pose.
    j = rows[:, 2].astype(int)
    parts = np.where(j >= 15, "strap", np.where((j >= 5) & (j <= 7), "case", "body"))
    return Contacts(rows, parts, np.where(j >= 15, 5+(j-15)//8, j),
                    "Case/strap points with normals. Toys use shape-pair impulse centroids")


def watch_clearance(t, item):
    from experiments.watch import setup
    setup()
    from geometry39 import convex, links, segment_ids
    h = clearance(t.p[:, item], convex(item)[0]*1000, t.plane)
    if item < 5:
        return h
    # Corner support for all eight physical links, including the buckle.
    corners = np.array(list(product([-.5, .5], repeat=3)))
    for k, (sign, j, a, b, _) in zip(segment_ids(item), links(item), strict=True):
        width = 21.8 if item == 5 else 17.9
        v = corners*[abs(b-a)-.14, width, 2.8 if item == 5 else 2.65]
        if sign > 0 and j == 2:
            v = np.vstack((v, corners*[6, width+3.5, 5.7]))
        h = np.minimum(h, clearance(t.p[:, k], v, t.plane))
    return h
