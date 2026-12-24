"""Write a self-contained CRF study report with auditable CSV tables."""
import argparse
import csv
import json
from collections import Counter, defaultdict
from html import escape
from pathlib import Path
from statistics import fmean


def text(x):
    if x is None:
        return ""
    if isinstance(x, (dict, list)):
        return json.dumps(x, ensure_ascii=False, allow_nan=False)
    return str(x)


def h(x):
    return escape(text(x))


def display(v):
    if v is None or v == "":
        return "—"
    if isinstance(v, float):
        return f"{v:.4g}"
    if isinstance(v, bool):
        return "Yes" if v else "No"
    return h(v)


def badge(x):
    colors = {"pass": "good", "clear": "good", "within": "good",
              "invalid": "bad", "failed": "bad", "missing": "bad", "outside": "bad"}
    return f'<span class="{colors.get(x, "warn")}">{h(x)}</span>'


def table(items, cols):
    if not items:
        return "<p>No records available.</p>"
    labels = {"legacy_score": "CRF v1", "score": "CRF v2", "legacy_physical_pass": "v1 pass",
              "tol": "Tolerance", "contact_f1": "Contact F1", "optional_issues": "Optional misses"}
    cells = "".join(f"<th>{h(labels.get(c, c.replace('_',' ').capitalize()))}</th>" for c in cols)
    rows = []
    for item in items:
        row = []
        for col in cols:
            v = item.get(col)
            cell = badge(v) if col in ("status", "check") and v else display(v)
            row.append(f"<td>{cell}</td>")
        rows.append("<tr>" + "".join(row) + "</tr>")
    return '<div class="scroll"><table><thead><tr>' + cells + "</tr></thead><tbody>" + "".join(rows) + "</tbody></table></div>"


def write_csv(path, items, required):
    keys = list(dict.fromkeys(required.split() + [k for item in items for k in item]))
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for row in items:
            writer.writerow({k: text(v) for k, v in row.items()})


def read(path):
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def extra(title, content):
    return f"<details><summary>{h(title)}</summary><pre>{h(json.dumps(content, ensure_ascii=False, indent=2))}</pre></details>"


def trial_details(row, stages, probes):
    v = row["verdict"]
    meta = {k: row.get(k) for k in ("id", "episode", "split", "owner")}
    trial = {**meta, **{k: val for k, val in v.items() if k != "stages"}, "model": row.get("model")}
    issues = {key: v.get(key, []) for key in ("failed", "missing", "invalid")}
    reasons = [key.capitalize() + " · " + ", ".join(map(str, names))
               for key, names in issues.items() if names]
    if v.get("score", 0) < 80 and v.get("status") != "invalid":
        reasons.append("CRF v2 below 80")
    if v.get("error"):
        reasons.append(str(v["error"]))
    trial["gate_reasons"] = " | ".join(reasons)
    stages_here, probes_here = [], []
    for name, s in v.get("stages", {}).items():
        local = {k: [g for g in names if g == "contact/" + name] for k, names in issues.items()}
        outside = 0
        for p in s.get("probes", []):
            check = "missing" if p.get("value") is None else "within" if p["within"] else "outside"
            if check != "within":
                if p["required"]:
                    local["missing" if check == "missing" else "failed"].append("dynamics/" + p["id"])
                else:
                    outside += 1
            probes_here.append({**meta, **p, "trial": meta["id"], "stage": name, "check": check})
        status = ("invalid" if local["invalid"] else "missing" if local["missing"] else
                  "failed" if local["failed"] else "review" if outside else
                  "clear" if s.get("probes") else "no probes")
        stages_here.append({**meta, "stage": name, **{k: val for k, val in s.items() if k != "probes"},
                            "status": status, "gates": sum(local.values(), []), "optional_issues": outside})
    stages.extend(stages_here)
    probes.extend(probes_here)
    title = " · ".join(h(meta[k]) for k in ("split", "owner", "id"))
    html = [f'<details><summary>{badge(v["status"])} EP {h(meta["episode"])} · {title} · v2 {display(v["score"])}</summary>']
    if reasons:
        html.append("<ul>" + "".join(f"<li>{h(r)}</li>" for r in reasons) + "</ul>")
    if v.get("parts"):
        html.append(table([v["parts"]], list(v["parts"])))
    if stages_here:
        html.append(table(stages_here, "stage status weight reasons contact interaction response dynamics gates optional_issues observed".split()))
        html.append("<details><summary>Inspect measurements</summary>" +
                    table(probes_here, "stage object id check required value kind target tol unit credit origin source".split()) +
                    "</details>")
    html.append(extra("Candidate and score metadata", trial) + "</details>")
    return trial, "".join(html)


def evidence(root, summary):
    episodes = sorted(set(summary.get("calibration", []) + summary.get("tests", []) +
                          [r["episode"] for r in summary["rows"]]))
    records, coverage, absent = [], [], []
    for ep in episodes:
        path = root / "evidence" / f"{ep}.json"
        payload = read(path)
        if payload is None:
            payload = read(path.with_name(f"{ep:06d}.json"))
        if not payload or not payload.get("records"):
            absent.append(ep)
            continue
        counts = defaultdict(Counter)
        for rec in payload["records"]:
            records.append({"episode": ep, **rec})
            counts[rec["modality"]][rec["status"]] += 1
        for modality, c in sorted(counts.items()):
            n = sum(c.values())
            coverage.append(dict(episode=ep, modality=modality, available=c["available"],
                                 unreliable=c["unreliable"], missing=c["missing"], occluded=c["occluded"], total=n,
                                 fraction=c["available"] / n))
    return records, coverage, absent


def grouped(trials):
    groups = defaultdict(list)
    for t in trials:
        groups[t["split"], t["owner"]].append(t)
    rows = []
    for (split, owner), group in groups.items():
        paired = [t for t in group if t.get("legacy_score") is not None]
        ok = sum(t["accepted"] for t in group)
        rows.append(dict(split=split, owner=owner, runs=len(group), episodes=len({t["episode"] for t in group}),
                         passed=ok, pass_rate=ok / len(group),
                         invalid=sum(t["status"] == "invalid" for t in group),
                         v2_mean=fmean(t["score"] for t in group), v2_min=min(t["score"] for t in group),
                         paired=len(paired), v1_paired=fmean(t["legacy_score"] for t in paired) if paired else None,
                         v2_paired=fmean(t["score"] for t in paired) if paired else None))
    return rows


STYLE = """
*{box-sizing:border-box}body{margin:0;background:#f4f7fa;color:#192b42;font:15px/1.55 system-ui,sans-serif}
main{max-width:1520px;margin:auto;padding:2.5vw}header{padding:30px;background:#102a43;color:white;border-radius:14px}
h1{font-size:clamp(26px,4vw,41px);margin:.2em 0}h2{font-size:21px;margin:0}header small{letter-spacing:.17em;color:#8cdac9}
nav{display:flex;flex-wrap:wrap;gap:14px;margin-top:15px}a{color:#066c65}header a{color:#c8f8ed}
section{padding:20px;background:white;border:1px solid #dee5eb;border-radius:14px;margin-top:18px}
p{color:#506477;max-width:100ch}.scroll{overflow:auto;max-height:67vh;margin:10px 0}
table{font-size:13px;border-spacing:0;width:100%;font-variant-numeric:tabular-nums}
th,td{text-align:left;padding:9px;border-bottom:1px solid #e3eaf2;vertical-align:top;max-width:44ch;overflow-wrap:anywhere;min-width:7ch}
th{position:sticky;top:0;background:#e8eff5;white-space:nowrap}tr:hover{background:#f0faf7}
details{padding:10px 0;border-top:1px solid #dde5ef}details details{margin-left:14px}
summary{cursor:pointer;font-weight:600;overflow-wrap:anywhere}pre,li{white-space:pre-wrap;overflow-wrap:anywhere}
pre{background:#f4f7fa;padding:14px;max-height:46vh;overflow:auto}
span{display:inline-block;padding:2px 7px;border-radius:5px;font-size:12px;font-weight:700;text-transform:uppercase}
.good{background:#ddf6ee;color:#06614d}.bad{background:#fce7e5;color:#952319}.warn{background:#fff0d5;color:#82500e}
"""


def save(root: Path, summary: dict):
    """Render a snapshot. Never rescore a trial or change source artifacts."""
    root = Path(root)
    out = root / "report"
    out.mkdir(parents=True, exist_ok=True)
    trials, stages, probes, details = [], [], [], defaultdict(list)
    for row in summary["rows"]:
        trial, rendered = trial_details(row, stages, probes)
        trials.append(trial)
        details[row["split"]].append(rendered)
    groups = grouped(trials)
    records, coverage, absent = evidence(root, summary)
    shared = grouped([r for r in trials if r["split"] == "test" and r["episode"] in summary["tests"]])
    links_by_model, reviews = [], []
    for f in sorted((root / "agents").glob("*/r?/coverage.json")):
        rec = read(f)
        turn = read(f.with_name("accepted.json"))
        role = f.parent.parent.name
        reviews.append(dict(role=role, round=f.parent.name, cited=rec["used"], deferred=rec["deferred"],
                            parameters=len(rec["links"]), attempt=turn["attempt"] + 1,
                            resumed=turn["meta"]["resumed"], seconds=turn["meta"]["seconds"]))
        for link in rec["links"]:
            links_by_model.append(dict(role=role, round=f.parent.name, **link))
    notes = {
        17: "Raw leader actions. Shared episodes are the intersection of the nested panels. Earlier work used this benchmark. An inconsistent source instruction blocks acceptance.",
        39: "One calibration replay with fixed corrections on episode 487. Episode 486 uses the measured follower. This changes both the scene and command stream. It is a transfer diagnostic.",
        5: "Single recording with the registered q16 motion. The repeat checks reset stability. The friction intervention checks sensitivity. The v1 column is an event-only comparison on the same traces."
    }
    exports = dict(shared=(shared,"split owner runs"), citations=(links_by_model,"role round parameter window channel"),
                   reviews=(reviews,"role round cited deferred"), groups=(groups, "split owner runs"), trials=(trials, "id episode split owner score accepted status legacy_score"),
                   stages=(stages, "id episode split owner stage status weight reasons"),
                   probes=(probes, "trial episode split owner stage object id check value target tol unit"),
                   evidence=(records, "episode stage modality status reason"),
                   coverage=(coverage, "episode modality available unreliable missing total fraction"))
    for key, (data, cols) in exports.items():
        write_csv(out / (key + ".csv"), data, cols)
    links = "".join(f'<a href="{key}.csv">{key.capitalize()} CSV</a>' for key in exports)
    task = h(summary["task"])
    order = sorted(details, key=lambda split: split != "test")
    parts = [f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Real2Sim · Task {task}</title><style>{STYLE}</style><main>
<header><small>REAL2SIM / EXPERIMENT REPORT</small><h1>Task {task} · Replay fidelity</h1>
Shots {h(summary.get('shots'))} &nbsp; · &nbsp; Calibration {h(summary.get('calibration'))}
&nbsp; · &nbsp; Test {h(summary.get('tests'))}
<nav>{links}</nav></header>
<section><h2>Study scope</h2><p>{h(notes.get(summary["task"], ""))}</p>
<p>Scores use 35% interaction, 30% dynamic response, 15% protection, 15% goal and 5% asset checks. Structural failures score zero.</p></section>
<section><h2>Common test episodes</h2>{table(shared, list(shared[0])) if shared else "<p>No independent episodes in this study.</p>"}</section>
<section><h2>All registered test panels</h2><p>Each row summarizes one owner and split. Invalid runs remain in the denominator.
Paired means use only runs with both CRF versions on the same trace. Rates and component credits range from 0 to 1.</p>"""]
    cols = list(groups[0]) if groups else []
    test_groups = [g for g in groups if g["split"] == "test"]
    parts.append(table(test_groups, cols) if test_groups else
                 "<p>No held-out results are recorded. Generalization remains untested in this report.</p>")
    parts.append("</section><section><h2>Calibration and controls</h2>")
    parts.append(table([g for g in groups if g["split"] != "test"], cols))
    parts.append("""</section><section><h2>Trial decisions</h2>
<p>CRF v2 requires a score of at least 80 and all mandatory checks. Stage weights are declared from the source windows before evaluation.
Clear means the listed stage contact and probe checks reported no issue. Review flags optional diagnostics.
Global gates remain on the trial. Open a trial to inspect measurements and sources.</p>
<p>For absolute targets, the measured value must lie within the stated tolerance. Minimum and maximum targets set one-sided limits.
Their tolerance controls the rate of credit loss beyond the limit. Proxy measurements rely on indirect evidence.</p>""")
    for split in order:
        parts.append("<h3>" + h(split.title()) + "</h3>")
        parts.append(table([t for t in trials if t["split"] == split],
                           "id episode owner status accepted legacy_score legacy_physical_pass score contact_f1 response probe_coverage gate_reasons".split()))
        parts.extend(details[split])
    parts.append("""</section><section><h2>Source evidence</h2>
<p>Availability counts recorded windows by modality. A camera sample does not guarantee visibility of the target.
Trial probe coverage measures the fraction of simulation probes with values.</p>""")
    if absent:
        parts.append("<p>Episodes without evidence records · " + h(absent) + "</p>")
    parts.append(table(coverage, list(coverage[0]) if coverage else []))
    parts.append("</section><section><h2>Experiment inputs</h2>")
    parts.append("<h3>Evidence review by role</h3><p>Every physical parameter has an observation, prior and prediction. References show traceability. A citation alone cannot demonstrate causal use.</p>")
    if reviews:
        parts.append(table(reviews,list(reviews[0])))
        parts.append("<details><summary>Parameter references</summary>" +
                     table(links_by_model, "role round parameter window stage object channel prior prediction measured".split()) + "</details>")
    parts.append(extra("Roles and episode assignments", summary.get("roles", {})))
    parts.append(extra("Model parameters by shot count", summary.get("models", {})))
    priors = read(root / "priors.json")
    if priors is not None:
        parts.append(extra("Parameter priors", priors))
    for folder in sorted((root / "agents").glob("*/r*")):
        path = folder / "answer.json"
        if not path.is_file():
            path = folder / "reply.json"
        if path.is_file():
            parts.append(extra(f"Recorded answer · {folder.parent.name} · {folder.name}", read(path)))
    parts.append("</section></main></html>")
    (out / "index.html").write_text("".join(parts), encoding="utf-8")


def self_test():
    from tempfile import TemporaryDirectory
    with TemporaryDirectory() as d:
        root = Path(d)
        (root / "evidence").mkdir()
        (root / "evidence/99.json").write_text('{"records":[{"modality":"depth","status":"unreliable"}]}')
        probe = dict(id="yaw", stage="thread", value=None, required=True, within=False)
        verdict = dict(status="invalid", accepted=False, score=74., legacy_score=93.,
                       missing=["dynamics/yaw"], stages=dict(thread=dict(weight=2, probes=[probe])))
        error = dict(status="invalid", accepted=False, score=0, failed=["solver_error"], error="<script>")
        summary = dict(task=5, shots=[1], calibration=[99], tests=[100], rows=[
            dict(id="a", owner="expert-1", episode=99, split="expert", verdict=verdict),
            dict(id="b", owner="k1", episode=100, split="test", verdict=error)])
        save(root, summary)
        folder = root / "report"
        html = (folder / "index.html").read_text()
        assert "&lt;script&gt;" in html and "dynamics/yaw" in html and "<script>" not in html
        for file, column, expected in [("stages","status","missing"), ("coverage","unreliable","1"),
                                       ("probes","trial","a"), ("groups","paired","1")]:
            with (folder / (file + ".csv")).open() as f:
                assert next(csv.DictReader(f))[column] == expected
        print("Report self-test passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
    elif args.root:
        save(args.root, read(args.root / "summary.json"))
    else:
        parser.error("Supply an experiment directory or --self-test")
