#!/usr/bin/env python3
"""Audit contact responses on aligned, frame-indexed evidence. No simulator or tracking."""
import argparse
import csv
import hashlib
import io
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np


def require(condition, message):
    if not condition:
        raise ValueError(message)


def number(x, low=0):
    require(type(x) in (float, int) and math.isfinite(x) and x >= low,
            f"expected a finite number >= {low}, got {x!r}")
    return x


def integer(x, low=0):
    require(type(x) is int and x >= low, f"expected an integer >= {low}, got {x!r}")
    return x


def interval(pair):
    a, b = map(integer, pair)
    require(a <= b, f"reversed interval {pair}")
    return a, b


def columns(field):
    return [field] if isinstance(field, str) else field


def read_frames(raw):
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig")))
    fields = reader.fieldnames or []
    require("frame" in fields and len(set(fields)) == len(fields), "invalid or duplicate CSV headers")
    frames = {}
    for row in reader:
        n = float(row["frame"])
        require(n.is_integer() and n >= 0 and n not in frames and None not in row,
                f"invalid or duplicate frame at CSV line {reader.line_num}")
        frames[int(n)] = row
    return frames


def samples(frames, names, a, b):
    data = []
    for n in range(a, b+1):
        row = frames.get(n, {})
        values = []
        for name in names:
            cell = row.get(name)
            if cell is None or not cell.strip() or not math.isfinite(float(cell)):
                return None, f"{name} F{n} missing or occluded"
            values.append(float(cell))
        data.append(values)
    x = np.array(data)
    return (x[:, 0] if x.shape[1] == 1 else x), None


def turn(x, c, a):
    # A signed, unwrapped rotation about the declared axis.
    y = np.rad2deg(np.unwrap(np.deg2rad(x)))
    base = float(np.median(y[:c["before"]-a+1]))
    lo, hi = c["extreme"]
    i = int(np.argmax(c["direction"] * y[lo-a:hi-a+1])) + lo-a
    start = np.flatnonzero(np.abs(y[c["before"]-a+1:]-base) > c["onset"])
    return dict(initial=base, extreme=float(y[i]), extreme_frame=a+i,
                onset_frame=int(start[0])+c["before"]+1 if start.size else None,
                turn=float(y[i]-base), recovery=float(np.median(y[c["after"]-a:])-y[i]))


def translation(x, c, a):
    u = x - x[:c["before"]-a+1].mean(axis=0)
    d = u[c["after"]-a:].mean(axis=0)
    radius = np.linalg.norm(u, axis=1)
    return dict(vector=d.tolist(), net=float(np.linalg.norm(d)),
                excursion=float(radius.max()), extreme_frame=a+int(radius.argmax()))


def swing(x, c, a):
    from scipy.signal import find_peaks
    y = x * c["direction"]
    opts = dict(prominence=c["prominence"], distance=c["distance"])
    p = find_peaks(y, **opts)[0]
    v = find_peaks(-y, **opts)[0]
    lows, amps = [], []
    for i, j in zip(p, [*p[1:], len(y)]):
        subset = v[(v > i) & (v < j)]
        k = int(subset[np.argmin(y[subset])]) if len(subset) else None
        lows.append(None if k is None else a+k)
        amps.append(None if k is None else float(y[i]-y[k]))
    decay = [None if b is None or not d else b/d for d, b in zip(amps, amps[1:])]
    return dict(peaks=(p+a).tolist(), troughs=lows, amplitudes=amps,
                periods=np.diff(p).tolist(), decay=decay)


def rebound(x, c, a):
    # Signed normal gap from the moving support, positive on separation.
    touching = x <= c["contact_band"]
    contact = np.flatnonzero(touching)
    if not len(contact):
        return dict(impact=None)
    i = int(contact[0])
    heights = x[i:]
    j = int(heights.argmax())
    returns = np.flatnonzero(touching[i+j+1:])
    bounce = bool(heights[j] > c["contact_band"])
    return dict(impact=i+a, height=float(heights[j]) if bounce else 0.,
                peak=a+i+j if bounce else None,
                recontact=a+i+j+1+int(returns[0]) if bounce and len(returns) else None)


def settle(x, c, a):
    center = float(np.median(x[-c["dwell"]:])) if "target" not in c else c["target"]
    bad = np.flatnonzero(abs(x-center) > c["band"])
    first = int(bad[-1])+1 if len(bad) else 0
    tail = len(x)-first
    state = "left_censored" if first == 0 else ("right_censored" if tail < c["dwell"] else "settled")
    return dict(center=center, state=state, tail=tail,
                settled_frame=a+first if state == "settled" else None,
                last_outside=a+first-1 if first else None)


def residual(x, c, a):
    return dict(span=float(np.ptp(x)))


MEASURES = dict(turn=turn, translation=translation, swing=swing, rebound=rebound,
                settle=settle, residual=residual)


def validate(c):
    kind = c["metric"]
    require(kind in MEASURES, f"unsupported metric {kind}")
    for key in ("id", "stage", "object", "event", "source", "unit", "basis"):
        require(isinstance(c[key], str) and c[key].strip(), f"missing {key}")
    require(c["role"] in ("required", "diagnostic"), "invalid role")
    a, b = interval(c["window"])
    require(a < b, "window needs at least two frames")
    n = len(columns(c["ref"]))
    require((n in (2, 3) if kind == "translation" else n == 1)
            and len(columns(c["sim"])) == n, "wrong number of axes")
    for key in ("ref", "sim"):
        names = columns(c[key])
        require(isinstance(names, list) and all(isinstance(s, str) and s.strip() for s in names)
                and len(set(names)) == n and "frame" not in names, f"invalid columns {names}")
    if kind in ("turn", "translation"):
        require(a <= integer(c["before"]) < integer(c["after"]) <= b, "bad baseline or end window")
    if kind in ("turn", "swing"):
        require(c["direction"] in (1, -1), "direction must be +1 or -1")
    if kind in ("turn", "rebound", "settle", "swing"):
        integer(c["timing"])
    if kind in ("turn", "translation", "rebound", "swing"):
        number(c["tol"])
    if kind == "turn":
        lo, hi = interval(c["extreme"])
        require(c["before"] < lo <= hi < c["after"] and c["unit"] == "deg", "check turn window or unit")
        number(c["onset"])
    elif kind == "translation":
        number(c["excursion_tol"])
    elif kind == "swing":
        integer(c["distance"], 1)
        k = integer(c["cycles"], 2)
        require(integer(c["max_peaks"]) >= k and number(c["prominence"]) > 0, "invalid peak settings")
        number(c["rel_tol"])
        require(interval(c["period"])[0] >= 1, "nonpositive period")
        if "decay_tol" in c:
            number(c["decay_tol"])
    elif kind == "rebound":
        number(c["contact_band"])
    elif kind == "settle":
        require(integer(c["dwell"], 2) <= b-a and number(c["band"]) > 0, "bad dwell or band")
        if "target" in c:
            number(c["target"], -math.inf)
    else:
        number(c["limit"])

def compare(c, ref, sim):
    failed, unknown, errors = [], [], {}
    kind = c["metric"]

    def check(label, error, limit):
        errors[label] = float(error)
        names = {"turn":"initial turn error", "recovery":"return rotation error", "onset_frame":"rotation onset error (frames)",
                 "settled_frame":"settling time error (frames)", "impact":"impact time error (frames)",
                 "peak":"rebound peak timing error (frames)", "recontact":"recontact time error (frames)"}
        if error > limit + 1e-9:
            failed.append(f"{names.get(label, label)} {error:.3g} > {limit:.3g}")

    def timing(key):
        if (ref[key] is None) != (sim[key] is None):
            failed.append(f"Missing or extra {key} event")
        elif ref[key] is not None:
            check(key, abs(ref[key]-sim[key]), c["timing"])

    if kind == "turn":
        for key in ("turn", "recovery"):
            check(key, abs(ref[key]-sim[key]), c["tol"])
        timing("onset_frame")
        errors["initial_deg"] = abs((sim["initial"]-ref["initial"]+180) % 360-180)
    elif kind == "translation":
        check("net displacement vector error", np.linalg.norm(np.subtract(ref["vector"], sim["vector"])), c["tol"])
        check("peak excursion error", abs(ref["excursion"]-sim["excursion"]), c["excursion_tol"])
    elif kind == "swing":
        n = c["cycles"]
        if not n <= len(ref["peaks"]) <= c["max_peaks"] or None in ref["amplitudes"][:n]:
            unknown.append("Reference extrema do not match the plan. Check signal quality and window bounds")
            return failed, unknown, errors
        if not n <= len(sim["peaks"]) <= c["max_peaks"]:
            failed.append(f'Peak count {len(sim["peaks"])}, expected {n}–{c["max_peaks"]}')
        for i in range(min(n, len(sim["peaks"]))):
            check(f"peak {i+1} timing error", abs(sim["peaks"][i]-ref["peaks"][i]), c["timing"])
            v, w = ref["amplitudes"][i], sim["amplitudes"][i]
            if w is None:
                failed.append(f"Missing trough after peak {i+1}")
            else:
                check(f"swing {i+1} amplitude error", abs(w-v), max(c["tol"], c["rel_tol"]*v))
            if i:
                lo, hi = c["period"]
                if not lo <= ref["periods"][i-1] <= hi:
                    unknown.append(f"Reference period {i} is outside the planned range")
                if not lo <= sim["periods"][i-1] <= hi:
                    failed.append(f"Period {i} is outside {lo}–{hi} frames")
                if "decay_tol" in c and sim["decay"][i-1] is not None:
                    check(f"decay ratio {i} error", abs(ref["decay"][i-1]-sim["decay"][i-1]), c["decay_tol"])
    elif kind == "rebound":
        if ref["impact"] in (None, c["window"][0]):
            unknown.append("Reference does not show both approach and impact")
        elif sim["impact"] is None:
            failed.append("No simulated impact")
        elif sim["impact"] == c["window"][0]:
            unknown.append("Simulation starts in contact. Extend the window earlier")
        else:
            timing("impact")
            check("rebound height error", abs(ref["height"]-sim["height"]), c["tol"])
            timing("peak")
            if ref["peak"] is not None and ref["recontact"] is None:
                unknown.append("Reference ends before recontact")
            else:
                timing("recontact")
    elif kind == "settle":
        if ref["state"] != "settled":
            unknown.append("Reference starts at rest or ends too soon to establish settling time")
        elif sim["state"] == "settled":
            timing("settled_frame")
        elif sim["state"] == "left_censored":
            if ref["settled_frame"]-c["window"][0] > c["timing"]:
                failed.append("Simulation is already at rest too early")
            else:
                unknown.append("Simulated motion before settling is missing")
        elif sim["last_outside"] >= ref["settled_frame"]+c["timing"]:
            failed.append("Simulation leaves the band after the latest permitted settling time")
        else:
            unknown.append("Simulation ends too soon")
    elif kind == "residual":
        if ref["span"] > c["limit"]:
            unknown.append("Reference exceeds the planned rest band")
        check("residual peak-to-peak span", sim["span"], c["limit"])
    return failed, unknown, errors


def audit(plan, frames):
    runs, checks = plan["runs"], plan["checks"]
    require(number(plan["fps"]) > 0, "positive fps required")
    require(isinstance(runs, list) and runs and all(isinstance(r, str) and r.strip() for r in runs)
            and len(set(runs)) == len(runs), "use unique run IDs")
    require(isinstance(checks, list) and checks and len({c["id"] for c in checks}) == len(checks),
            "provide checks with unique IDs")
    rows = []
    for c in checks:
        validate(c)
        a, b = c["window"]
        ref_names = columns(c["ref"])
        sim_names = [[s.replace("{run}", r) for s in columns(c["sim"])] for r in runs]
        require(len({tuple(names) for names in sim_names}) == len(runs)
                and all(not set(ref_names).intersection(names) for names in sim_names),
                f'{c["id"]} needs distinct reference and run signals')
        measure = MEASURES[c["metric"]]
        x, missing = samples(frames, ref_names, a, b)
        ref = measure(x, c, a) if not missing else None
        for run, names in zip(runs, sim_names):
            y, gap = samples(frames, names, a, b)
            sim = measure(y, c, a) if not gap else None
            if gap or missing:
                failed, unknown, errors = [], [msg for msg in (missing, gap) if msg], {}
            else:
                failed, unknown, errors = compare(c, ref, sim)
            status = "mismatch" if failed else ("unknown" if unknown else "pass")
            row = {k: c[k] for k in ("id", "stage", "object", "event", "metric", "unit", "window",
                                    "source", "basis", "role")}
            rows.append(dict(row, run=run, status=status, ref=ref, sim=sim, errors=errors,
                             issues=failed+unknown))
    summary = {}
    for run in runs:
        counts = Counter(r["status"] for r in rows if r["role"] == "required" and r["run"] == run)
        verdict = "mismatch" if counts["mismatch"] else ("unknown" if counts["unknown"] or not counts else "pass")
        summary[run] = dict(verdict=verdict, required=dict(counts))
    return dict(summary=summary, rows=rows)

LABELS = dict(turn="Rotation", translation="Translation", swing="Swing", settle="Settling",
              rebound="Rebound", residual="Residual motion", pass_="Pass", mismatch="Mismatch", unknown="Insufficient evidence")
LABELS["pass"] = LABELS.pop("pass_")


def describe(metric, v, fps):
    if v is None:
        return "Missing"
    def frame(k):
        return "—" if k is None else f"F{k}"
    def series(items):
        return " / ".join("—" if i is None else f"{i:.2f}" if isinstance(i, float) else str(i)
                          for i in items) or "—"
    if metric == "turn":
        return (f'Initial {v["initial"]:.2f}, onset {frame(v["onset_frame"])}, '
                f'turn {v["turn"]:+.2f}, return {v["recovery"]:+.2f}')
    if metric == "translation":
        return f'Net {v["net"]:.2f}, peak {v["excursion"]:.2f}'
    if metric == "swing":
        return (f'Peaks ({len(v["peaks"])}) at {series(v["peaks"])}, periods {series(v["periods"])} frames, '
                f'amplitudes {series(v["amplitudes"])}, successive ratios {series(v["decay"])}')
    if metric == "rebound":
        if v["impact"] is None:
            return "No impact"
        return (f'Impact {frame(v["impact"])}, rebound {v["height"]:.2f}, '
                f'peak {frame(v["peak"])}, recontact {frame(v["recontact"])}')
    if metric == "settle":
        n = v["settled_frame"]
        if n is None:
            return "Already settled at start" if v["state"] == "left_censored" else "Window ends too early"
        return f'F{n} ({n/fps:.2f} s)'
    return f'Peak-to-peak span {v["span"]:.2f}'


def markdown(plan, result):
    def clean(x):
        return str(x).replace("|", "/").replace("\n", " ")
    lines = [f'# Dynamic response audit · {clean(plan.get("title", ""))}', "", clean(plan.get("scope", "")), "",
             f'Source rate {plan["fps"]} Hz. Each row is evaluated separately. Only required checks determine the overall verdict.', ""]
    for run, info in result["summary"].items():
        lines += [f'## {clean(run)} {LABELS[info["verdict"]]}', "",
                  "|Stage / object|Check / frames|Real|Simulated|Verdict and reasons|",
                  "|---|---|---|---|---|"]
        for r in result["rows"]:
            if r["run"] != run:
                continue
            m, (a, b) = r["metric"], r["window"]
            detail = ", ".join([LABELS[r["status"]], *r["issues"]])
            if r["role"] == "diagnostic":
                detail = "Diagnostic only, "+detail
            cells = [f'{r["stage"]} / {r["object"]}', f'{LABELS[m]} ({r["unit"]}) F{a}–{b} · {r["id"]}',
                     describe(m, r["ref"], plan["fps"]), describe(m, r["sim"], plan["fps"]), detail]
            lines.append("|"+"|".join(map(clean, cells))+"|")
        lines.append("")
    lines += ["## Evidence and tolerance rationale", "", "|Check|Trigger|Signal source|Rationale|", "|---|---|---|---|"]
    for c in plan["checks"]:
        lines.append("|"+"|".join(clean(c[k]) for k in ["id", "event", "source", "basis"])+"|")
    lines += ["", "See audit.json in this directory for full precision, thresholds and input checksums.", ""]
    return "\n".join(lines)



def plot_page(plan, result, frames):
    """Read-only curves, with exactly the same frame windows as the audit."""
    charts = []
    for c in plan["checks"]:
        a, b = c["window"]
        kind = c["metric"]
        rows = [r for r in result["rows"] if r["id"] == c["id"]]
        axes = columns(c["ref"])
        series = []
        for i, row in enumerate([rows[0], *rows]):
            names = axes if not i else [x.replace("{run}", row["run"]) for x in columns(c["sim"])]
            x, missing = samples(frames, names, a, b)
            values = []
            if not missing:
                if kind == "turn":
                    x = np.rad2deg(np.unwrap(np.deg2rad(x)))
                    x -= np.median(x[:c["before"]-a+1])
                elif kind == "translation":
                    x -= x[:c["before"]-a+1].mean(axis=0)
                elif kind == "residual":
                    x -= np.median(x)
                values = np.atleast_2d(x.T).tolist()
            series.append(dict(name=row["run"] if i else "Real", values=values,
                               status=LABELS[row["status"]] if i else "Reference",
                               issues=", ".join(row["issues"]) if i else "",
                               summary=describe(kind, row["sim" if i else "ref"], plan["fps"])))
        note = dict(turn="angles relative to the pre-contact median", translation="displacements from the initial window mean",
                    residual="changes relative to each window median").get(kind, "input measurements")
        charts.append(dict(metric=kind, name=f'{c["stage"]} · {c["object"]} · {LABELS[kind]} · {c["id"]}',
                           axes=axes, unit=c["unit"], begin=a, end=b, source=c["source"], note=note,
                           basis=c["basis"], role=c["role"], series=series))
    data = dict(charts=charts, title=plan.get("title", "Real2Sim"), scope=plan.get("scope", ""),
                fps=plan["fps"], summary={k: LABELS[v["verdict"]] for k, v in result["summary"].items()})
    template = Path(__file__).resolve().parents[1]/"assets/dynamics/curves.html.in"
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    return template.read_text(encoding="utf-8").replace("/*DATA*/", payload)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec", type=Path, help="audit plan, CSV relative to plan")
    parser.add_argument("--out", type=Path, required=True, help="report directory")
    parser.add_argument("--strict", action="store_true", help="exit 1 on mismatch or insufficient required evidence")
    parser.add_argument("--candidate", help="apply strict exit status only to this run ID, still report all runs")
    parser.add_argument("--task", type=int, help="check task ID against plan")
    parser.add_argument("--episode", type=int, help="check episode ID against plan")
    args = parser.parse_args()
    try:
        spec = args.spec.read_bytes()
        plan = json.loads(spec)
        for key in ("task", "episode"):
            if getattr(args, key) is not None:
                require(plan.get(key) == getattr(args, key), f"{key} does not match plan")
        require(args.candidate is None or (args.strict and args.candidate in plan["runs"]),
                "--candidate requires --strict and an ID in runs")
        data_path = args.spec.parent / plan["data"]
        raw = data_path.read_bytes()
        frames = read_frames(raw)
        result = audit(plan, frames)
        page = plot_page(plan, result, frames)
        result["plan"] = plan
        result["sha256"] = {k: hashlib.sha256(v).hexdigest() for k, v in
                            (("plan", spec), ("data", raw), ("script", Path(__file__).read_bytes()))}
        out = args.out
        for name in ("audit.json", "audit.csv", "report.md", "curves.html"):
            require((out/name).resolve() not in (args.spec.resolve(), data_path.resolve()),
                    "output would overwrite input")
        out.mkdir(parents=True, exist_ok=True)
        (out/"audit.json").write_text(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2)+"\n",
                                      encoding="utf-8")
        with (out/"audit.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(result["rows"][0]))
            writer.writeheader()
            for row in result["rows"]:
                writer.writerow({k: v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
                                 for k, v in row.items()})
        (out/"curves.html").write_text(page, encoding="utf-8")
        (out/"report.md").write_text(markdown(plan, result), encoding="utf-8")
    except (OSError, ImportError, ValueError, KeyError, TypeError, OverflowError, csv.Error) as e:
        parser.error(str(e))
    for run, info in result["summary"].items():
        issues = [r["id"] for r in result["rows"] if r["run"] == run and
                  r["role"] == "required" and r["status"] != "pass"]
        print(run, info["verdict"], info["required"], " ".join(issues))
    print(out/"report.md", out/"curves.html", sep="\n")
    if args.strict and any(v["verdict"] != "pass" for k, v in result["summary"].items()
                           if not args.candidate or k == args.candidate):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

