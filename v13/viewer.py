"""Render a self-contained, offline scene repair review from immutable trial receipts.

The presentation layer never calls the simulator or recomputes a verdict.
"""
import csv
import json
from pathlib import Path

from experiments.io import load, sha


_FIELDS = ("id", "episode", "split", "owner", "operator", "run")
_GATES = ("initial", "inventory", "settled", "collision", "interaction", "tracking")
_ROWDATA = ("object", "stage", "role", "start", "end", "frame", "status", "reason", "source", "metrics")
_RECORDS = ("quality", "graph", "probe", "environment", "recipe", "calibration")


def _compact(obj):
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def _field(x):
    if isinstance(x, (dict, list)):
        return _compact(x)
    if isinstance(x, str) and x.lstrip().startswith(("=", "+", "-", "@", "\t", "\r")):
        return "'" + x
    return x


def _trial(root, row):
    trial = {k: row.get(k) for k in _FIELDS}
    name = trial["id"]
    if not isinstance(name, str) or not name or name in {".", ".."} or Path(name).name != name:
        raise ValueError("Invalid trial identifier")
    reviews = (root / "reviews").resolve()
    folder = (reviews / name).resolve()
    if not folder.is_relative_to(reviews):
        raise ValueError("Review path outside its trial")
    verdict = row["verdict"]
    trial["verdict"] = {k: verdict.get(k) for k in
                        ("status", "accepted", "score", "strict_verified", "error")}
    trial["receipts"] = {}
    for key in _RECORDS:
        path = folder / (key + ".json")
        expected = row.get("proofs", {}).get(path.name)
        if not path.is_file():
            if expected:
                raise ValueError("Missing signed review " + path.name)
            continue
        if not path.resolve().is_relative_to(folder):
            raise ValueError("Review file outside its trial")
        fingerprint = sha(path)
        if expected and fingerprint != expected:
            raise ValueError("Changed review " + path.name)
        trial[key] = load(path)
        trial["receipts"][key] = fingerprint
    if not verdict.get("error") and not {"quality", "graph"} <= set(trial):
        raise ValueError("Trial lacks quality or interaction evidence " + name)
    for key in ("graph", "quality"):
        if trial.get(key, {}).get("episode", trial["episode"]) != trial["episode"]:
            raise ValueError("Episode mismatch " + name)
    return trial


def _checks(items):
    for item in items:
        fields = [item[k] for k in _FIELDS]
        gates = item.get("quality", {}).get("gates", {})
        for gate in _GATES:
            for row in gates.get(gate, {}).get("rows", []):
                yield fields + [gate] + [row.get(k) for k in _ROWDATA]
        graph = item.get("graph", {})
        for event in graph.get("events", []):
            for p in event.get("phases", []):
                yield fields + ["phase", event["object"], event["stage"], p["id"], p["start"], p["end"],
                                 None, p["status"], p.get("failed_checks"), event.get("source"), p]
        for edge in graph.get("edges", []):
            yield fields + ["contact", edge["a"], None, edge["kind"], edge["start"], edge["end"],
                             edge["peak_frame"], "observed", edge["b"], "PhysX impulse", edge]
        probe = item.get("probe") or {}
        for k, rec in [("fixture", probe.get("fixtures")), ("same_clock", probe.get("same_clock"))] + [
                ("convergence", r) for r in probe.get("convergence", [])]:
            for name, data in (rec or {}).get("objects", {}).items():
                yield fields + [k, name, None, (rec or {}).get("hz"), None, None, None,
                                 data.get("status"), None, "Independent PhysX diagnostic", data]


def save(root: Path, summary: dict, output: Path | None = None):
    """Write index.html and checks.csv. No other files are required to view the report."""
    root = Path(root)
    out = Path(output) if output is not None else root / "report"
    out.mkdir(parents=True, exist_ok=True)
    items = [_trial(root, r) for r in summary["rows"]]
    if len({r["id"] for r in items}) != len(items):
        raise ValueError("Repeated trial identifier")
    payload = {k: summary.get(k) for k in ("task", "version", "freeze", "selected", "decisions")}
    payload["rows"] = items
    for item in items:
        if summary.get("task") is not None and item.get("graph", {}).get("task", summary["task"]) != summary["task"]:
            raise ValueError("Review for another task")
    encoded = _compact(payload).replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    html = Path(__file__).with_name("viewer.html").read_text(encoding="utf-8")
    if html.count("__REVIEW_PAYLOAD__") != 1:
        raise ValueError("Invalid dashboard template")
    (out / "index.html").write_text(html.replace("__REVIEW_PAYLOAD__", encoded), encoding="utf-8")
    with (out / "checks.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow([*_FIELDS, "section", *_ROWDATA])
        for record in _checks(items):
            writer.writerow([_field(f) for f in record])
    return out / "index.html"
