#!/usr/bin/env python3
"""Read-only comparison of two synchronized Real2Sim NPZ logs. Requires NumPy."""
import argparse
import json
import math
import sys
from pathlib import Path
from zipfile import BadZipFile

import numpy as np


def read_log(path):
    with np.load(path, allow_pickle=False) as raw:
        arrays = {k: raw[k] for k in ("pose", "t", "commands") if k in raw}
    for k, a in arrays.items():
        if a.dtype.kind not in "fiu" or not np.isfinite(a).all():
            raise ValueError(f"{path} / {k} requires finite real values")
    p = arrays.get("pose")
    if p is None or p.ndim != 3 or p.shape[-1] != 7 or p.shape[0] < 2 or not p.shape[1]:
        raise ValueError(f"{path} requires pose[T,B,7] with at least two samples")
    if "t" in arrays:
        t = arrays["t"].astype(float)
        if t.shape != (len(p),) or np.any(np.diff(t) <= 0):
            raise ValueError(f"{path} requires strictly increasing timestamps t with the same length as pose")
    if "commands" in arrays:
        u = arrays["commands"]
        if u.ndim != 2 or u.shape[0] != len(p) - 1 or not u.shape[1]:
            raise ValueError(f"{path} requires commands[T-1,A]. Row i advances state i to state i+1")
    p = p.astype(float)
    q = p[..., 3:]
    norm = np.linalg.norm(q, axis=-1, keepdims=True)
    if np.any(np.abs(norm - 1) > 1e-3):
        raise ValueError(f"{path} contains non-unit quaternions. Check the fields and sampling")
    q /= norm
    arrays["pose"] = p
    return arrays


def interval(raw, size):
    lo, hi = map(int, raw.split(":"))
    if not 0 <= lo <= hi < size:
        raise ValueError(f"Range {raw} is outside the valid indices 0 to {size-1}")
    return lo, hi


def indices(raw, size):
    ids = list(map(int, raw.split(",")))
    if len(set(ids)) != len(ids) or min(ids) < 0 or max(ids) >= size:
        raise ValueError(f"Indices {raw} include duplicate or out-of-range values")
    return ids


def angle(q, r):
    # Normalize once on load. Take the shorter arc under q == -q.
    x = np.linalg.norm(q - r, axis=-1)
    y = np.linalg.norm(q + r, axis=-1)
    return np.degrees(4 * np.arctan2(np.minimum(x, y), np.maximum(x, y)))


def spans(mask):
    edges = np.diff(np.r_[0, mask.astype(int), 0])
    return np.column_stack((np.flatnonzero(edges == 1), np.flatnonzero(edges == -1) - 1)).tolist()


def compare(args):
    a, b = read_log(args.base), read_log(args.trial)
    x, y = a["pose"], b["pose"]
    if x.shape != y.shape:
        raise ValueError("Trajectory shapes differ. Align timestamps, bodies and coordinate frames first")
    if ("t" in a) != ("t" in b) or ("t" in a and not np.allclose(a["t"], b["t"], atol=1e-9, rtol=0)):
        raise ValueError("Timestamps differ. Align the samples before comparison")
    n, nb = x.shape[:2]
    lo, hi = interval(args.window, n) if args.window else (0, n-1)
    if lo == hi:
        raise ValueError("At least two samples are required to measure rotation between frames")
    bodies = indices(args.bodies, nb) if args.bodies else list(range(nb))
    if args.same_through is not None and not 0 <= args.same_through < n:
        raise ValueError("Prefix index out of range")
    for limit in (args.max_final_mm, args.max_final_deg, args.max_turn_deg):
        if limit is not None and (not np.isfinite(limit) or limit < 0):
            raise ValueError("Limits must be finite and nonnegative")

    issues = []
    out = dict(samples=n, body_count=nb, window=[lo, hi],
               time_check="t matched" if "t" in a else "assumed aligned by index",
               checks_failed=issues, bodies={})
    if "commands" in a and "commands" in b:
        u, v = a["commands"], b["commands"]
        if u.shape != v.shape:
            raise ValueError("Command shapes differ. Check the action interfaces first")
        changed = u != v
        out["commands"] = dict(changed_rows=spans(changed.any(1)),
                               changed_columns=np.flatnonzero(changed.any(0)).tolist())
        if args.edit:
            i, j = interval(args.edit[0], len(u))
            cols = indices(args.edit[1], u.shape[1])
            allowed = np.zeros_like(changed)
            allowed[i:j+1, cols] = True
            if np.any(changed & ~allowed):
                first = np.argwhere(changed & ~allowed)[0].tolist()
                issues.append(f"First command edit outside the permitted region [row,column] = {first}")
    else:
        if args.edit:
            raise ValueError("Both logs need commands to verify edit bounds")
        out["commands"] = None

    pos = 1000 * np.linalg.norm(x[..., :3] - y[..., :3], axis=-1)
    rot = angle(x[..., 3:], y[..., 3:])
    if args.same_through is not None:
        # All bodies, including those outside the reporting subset.
        k = args.same_through
        diverged = np.flatnonzero(((pos[:k+1] > 0) | (rot[:k+1] > 0)).any(1))
        out["same_through_requested"] = k
        if diverged.size:
            issues.append(f"Body poses differ in the specified prefix starting at index {diverged[0]}")
    for body in bodies:
        def peak_turn(p):
            q = p[lo:hi+1, body, 3:]
            turn = angle(q[:-1], q[1:])
            j = int(turn.argmax())
            return {"deg": float(turn[j]), "from": lo+j, "to": lo+j+1}
        stats = dict(base_peak_turn=peak_turn(x), trial_peak_turn=peak_turn(y),
                     window_max_delta_mm=float(pos[lo:hi+1, body].max()),
                     window_max_delta_deg=float(rot[lo:hi+1, body].max()),
                     final_delta_mm=float(pos[-1, body]), final_delta_deg=float(rot[-1, body]))
        out["bodies"][str(body)] = stats
        for key, value, cap in (
            ("final position error (mm)", stats["final_delta_mm"], args.max_final_mm),
            ("final orientation error (deg)", stats["final_delta_deg"], args.max_final_deg),
            ("maximum trial rotation per step in window (deg)", stats["trial_peak_turn"]["deg"], args.max_turn_deg),
        ):
            # Ignore double-precision roundoff at an exact inclusive threshold.
            if cap is not None and value > cap and not math.isclose(value, cap, rel_tol=1e-13):
                issues.append(f"Body {body} exceeds the {key} limit, {value:.6g} > {cap:g}")
    return out


def main():
    cli = argparse.ArgumentParser(description=(
        "Compare two aligned NPZ files read-only. pose[T,B,7] contains XYZ in meters and a unit quaternion. "
        "Use matching frames, body order, reference points and clocks. Optional t[T] is in seconds. "
        "Indices are zero-based and inclusive. JSON reports only the requested checks. Evaluate task success separately."))
    cli.add_argument("base", type=Path)
    cli.add_argument("trial", type=Path)
    cli.add_argument("--window", metavar="I:J", help="Window for local metrics. Final metrics always use the last sample in the full log")
    cli.add_argument("--bodies", help="Body indices to report and test, e.g. 0,1,2. Default is all bodies")
    cli.add_argument("--edit", nargs=2, metavar=("I:J", "COLS"),
                     help="Allow edits only in these rows and columns of commands[T-1,A], e.g. 460:504 0,1,2,3,4,5")
    cli.add_argument("--same-through", type=int, metavar="K", help="Require identical poses of all bodies through K inclusive, allowing equivalent quaternions")
    cli.add_argument("--max-final-mm", type=float, help="Maximum final position error in mm")
    cli.add_argument("--max-final-deg", type=float, help="Maximum final 3D orientation error in degrees")
    cli.add_argument("--max-turn-deg", type=float, help="Maximum per-step rotation in degrees within the trial window")
    args = cli.parse_args()
    try:
        result = compare(args)
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    except (OSError, ValueError, TypeError, BadZipFile, EOFError) as e:
        cli.error(str(e))
    return int(bool(result["checks_failed"]))


if __name__ == "__main__":
    sys.exit(main())
