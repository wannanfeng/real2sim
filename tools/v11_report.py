"""Render a self-contained English EvidenceReplay 10 report from recorded verdicts."""
import argparse
import csv
import json
from collections import Counter, defaultdict
from html import escape
from pathlib import Path
from statistics import fmean


DIMENSIONS = "geometry initial contact motion dynamics physical goal".split()
STRICT = ("verified frames substeps hz max_joint_error_rad max_grip_error max_tcp_error_mm "
          "max_driver_error_mm max_pad_error_mm max_rotation_deg obs_sha256")
META = "id episode split owner"
GROUP = ("split owner runs episodes passed pass_rate invalid verified paired v2_paired "
         "v3_paired v3_mean v3_min")
EXPORTS = {
    "trials": META + " score accepted status uncapped_score v2_score v2_accepted gate_reasons",
    "strict": META + " " + STRICT,
    "dimensions": META + " " + " ".join(DIMENSIONS) + " coverage physical_status initial_status",
    "gates": META + " category reason",
    "stages": META + " stage status weight reasons available n_probes probe_coverage",
    "probes": "trial episode split owner stage object id check value target tol unit",
    "groups": GROUP, "shared": GROUP,
    "evidence": "episode stage modality status reason",
    "coverage": "episode modality available unreliable missing occluded total fraction",
    "reviews": "role round cited deferred", "citations": "role round parameter window channel",
}
LABELS = {
    "id": "ID", "score": "CRF v3.1", "v2_score": "CRF v2", "v2_accepted": "v2 accepted",
    "uncapped_score": "Uncapped v3", "verified": "Verified", "obs_sha256": "Observation SHA-256",
    "hz": "Physics Hz", "max_joint_error_rad": "Joint (rad)", "max_grip_error": "Gripper",
    "max_tcp_error_mm": "TCP (mm)", "max_driver_error_mm": "Driver (mm)",
    "max_pad_error_mm": "Pad (mm)", "max_rotation_deg": "Rotation (°)",
    "tol": "Tolerance", "coverage": "Weight covered", "gate_reasons": "Decision details",
    "n_probes": "Probes", "contact_f1": "Contact F1", "initial_status": "Initial evidence",
    "physical_status": "Physical validation", "critical_failures": "Critical failures",
}


def read(path):
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))


def text(x):
    if x is None:
        return ""
    if isinstance(x, (dict, list)):
        return json.dumps(x, ensure_ascii=False, allow_nan=False)
    return str(x)


def h(x):
    return escape(text(x))


def display(x):
    if x is None or x == "":
        return "—"
    if isinstance(x, bool):
        return "Yes" if x else "No"
    if isinstance(x, float):
        return f"{x:.5g}"
    return h(x)


def badge(value):
    good = ("pass", "within", "clear", "independent", "verified", "Yes")
    bad = ("invalid", "failed", "outside", "missing", "non-event", "No")
    color = "good" if value in good else "bad" if value in bad else "warn"
    return f'<span class="{color}">{h(value)}</span>'


def table(items, columns):
    if not items:
        return "<p>No records available.</p>"
    cols = columns.split()
    labels = "".join(f"<th>{h(LABELS.get(c, c.replace('_', ' ').capitalize()))}</th>" for c in cols)
    lines = []
    for item in items:
        cells = []
        for c in cols:
            value = item.get(c)
            if c in ("status", "check", "physical_status", "initial_status"):
                cell = badge(value or "unknown")
            elif c in ("verified", "accepted"):
                cell = badge("unknown" if value is None else "Yes" if value else "No")
            else:
                cell = display(value)
            cells.append(f"<td>{cell}</td>")
        lines.append("<tr>" + "".join(cells) + "</tr>")
    return ('<div class="scroll" tabindex="0"><table><thead><tr>' + labels +
            "</tr></thead><tbody>" + "".join(lines) + "</tbody></table></div>")


def write_csv(path, items, columns):
    # Prevent spreadsheet clients from treating untrusted text as a formula.
    def field(v):
        if isinstance(v, str) and v.lstrip().startswith(("=", "+", "-", "@")):
            return "'" + v
        return text(v)

    keys = list(dict.fromkeys(columns.split() + [k for item in items for k in item]))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow([field(k) for k in keys])
        for item in items:
            writer.writerow([field(item.get(k)) for k in keys])


def extra(title, obj):
    body = h(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False))
    return f"<details><summary>{h(title)}</summary><pre>{body}</pre></details>"


def grouped(trials):
    groups = defaultdict(list)
    for t in trials:
        groups[t["split"], t["owner"]].append(t)
    rows = []
    for (split, owner), group in groups.items():
        paired = [t for t in group if t.get("v2_score") is not None and t.get("score") is not None]
        scores = [t["score"] for t in group if t.get("score") is not None]
        passed = sum(t.get("accepted") is True for t in group)
        rows.append(dict(split=split, owner=owner, runs=len(group), episodes=len({t["episode"] for t in group}),
                         passed=passed, pass_rate=passed / len(group),
                         invalid=sum(t.get("status") == "invalid" for t in group),
                         verified=sum(t["verified"] is True for t in group),
                         v3_mean=fmean(scores) if scores else None, v3_min=min(scores, default=None),
                         paired=len(paired), v2_paired=fmean(t["v2_score"] for t in paired) if paired else None,
                         v3_paired=fmean(t["score"] for t in paired) if paired else None))
    return rows


def evidence(root, summary, data):
    episodes = set(summary.get("calibration", []) + summary.get("tests", []))
    episodes.update(t["episode"] for t in data["trials"] if t["episode"] is not None)
    absent = []
    for ep in sorted(episodes, key=str):
        payload = {}
        if str(ep).isascii() and str(ep).isdigit():
            for stem in (str(ep), str(ep).zfill(6)):
                payload = read(root / "evidence" / (stem + ".json"))
                if payload:
                    break
        if not payload or not payload.get("records"):
            absent.append(ep)
            continue
        counts = defaultdict(Counter)
        for rec in payload["records"]:
            data["evidence"].append({**rec, "episode": ep})
            counts[rec["modality"]][rec["status"]] += 1
        for modality, c in sorted(counts.items()):
            n = sum(c.values())
            data["coverage"].append(dict(episode=ep, modality=modality, available=c["available"],
                                         unreliable=c["unreliable"], missing=c["missing"],
                                         occluded=c["occluded"], total=n, fraction=c["available"] / n))
    return absent


def reviews(root, data):
    answers = []
    for folder in sorted((root / "agents").glob("*/r*")):
        role = folder.parent.name
        rec = read(folder / "coverage.json")
        if rec:
            turn = read(folder / "accepted.json") or {}
            meta = turn.get("meta", {})
            data["reviews"].append(dict(role=role, round=folder.name, cited=rec.get("used"),
                                        deferred=rec.get("deferred"), parameters=len(rec.get("links", [])),
                                        attempt=turn["attempt"] + 1 if "attempt" in turn else None,
                                        resumed=meta.get("resumed"), seconds=meta.get("seconds")))
            for link in rec.get("links", []):
                data["citations"].append(dict(link, role=role, round=folder.name))
        answer = read(folder / "answer.json") or read(folder / "reply.json")
        if answer:
            answers.append(extra(f"Recorded answer · {role} · {folder.name}", answer))
    return "".join(answers)


def stage_details(meta, verdict, data):
    stages, probes = [], []
    registered = verdict.get("stages", {})
    # Names can overlap, for example yellow_left and yellow_left_miss.
    def owner(gate):
        if gate.startswith("contact/"):
            return gate.split("/", 1)[1]
        return max((n for n in registered if gate.startswith(n + "_")), key=len, default=None)

    for name, stage in registered.items():
        local = {k: [g for g in verdict.get(k, []) if owner(g) == name]
                 for k in ("failed", "missing", "invalid")}
        optional = available = 0
        tests = stage.get("probes", [])
        for probe in tests:
            key = "dynamics/" + probe["id"]
            conditional = verdict.get("conditional_missing", [])
            if probe.get("value") is None:
                check = "non-event" if key in conditional or probe["id"] in conditional else "missing"
            else:
                available += 1
                check = "within" if probe.get("within") else "outside"
            if check != "within":
                if probe.get("required"):
                    local["missing" if check == "missing" else "failed"].append(key)
                else:
                    optional += 1
            probes.append({**meta, **probe, "trial": meta["id"], "stage": name, "check": check})
        status = ("invalid" if local["invalid"] else "missing" if local["missing"] else
                  "failed" if local["failed"] else "review" if optional else "clear" if tests else "no probes")
        stages.append({**meta, **{k: v for k, v in stage.items() if k != "probes"}, "stage": name,
                       "status": status, "gates": sum(local.values(), []), "optional_issues": optional,
                       "available": available, "n_probes": len(tests),
                       "probe_coverage": available / len(tests) if tests else None})
    data["stages"].extend(stages)
    data["probes"].extend(probes)
    if not stages:
        return "<p>No stage measurements recorded.</p>"
    return (table(stages, "stage status available n_probes probe_coverage contact interaction response "
                  "dynamics gates optional_issues weight reasons observed") +
            "<details><summary>Inspect measurements and targets</summary>" +
            table(probes, "stage object id check required value kind target tol unit credit origin source") +
            "</details>")


def trial_details(row, data):
    v = row["verdict"]
    meta = {k: row.get(k) for k in META.split()}
    strict = v.get("strict") or {"verified": v.get("strict_verified")}
    physical = v.get("physical_validation") or {}
    initial = v.get("initial_validation") or {}
    dims = {**meta, **{k: v.get("parts", {}).get(k) for k in DIMENSIONS},
            "coverage": v.get("coverage"), "physical_status": physical.get("status"),
            "initial_status": initial.get("status"), "physical_coverage": physical.get("coverage"),
            "initial_coverage": initial.get("coverage"), "independent": physical.get("independent"),
            "position_max_mm": initial.get("position_max_mm"), "rotation_max_deg": initial.get("rotation_max_deg")}
    data["strict"].append({**strict, **meta, "command_sha256": row.get("command_sha256")})
    data["dimensions"].append(dims)
    reasons = []
    for key in ("critical_failures", "failed", "missing", "invalid", "source_issues", "conditional_missing"):
        issues = v.get(key) or []
        for issue in issues:
            data["gates"].append(dict(meta, category=key, reason=issue))
        if issues:
            reasons.append(key.replace("_", " ").capitalize() + " · " + ", ".join(map(text, issues)))
    if v.get("score") is not None and v["score"] < 0.80:
        reasons.append("CRF v3.1 below 0.80")
    if v.get("error"):
        reasons.append(text(v["error"]))
        data["gates"].append(dict(meta, category="error", reason=v["error"]))
    trial = {**{k: value for k, value in row.items() if k != "verdict"},
             **{k: value for k, value in v.items() if k != "stages"}, **meta,
             "verified": strict.get("verified"), "physical_status": physical.get("status"),
             "gate_reasons": " | ".join(reasons)}
    data["trials"].append(trial)
    title = " · ".join(display(meta[k]) for k in ("split", "owner", "id"))
    body = [f'<details class="trial"><summary>{badge(v.get("status", "unknown"))} '
            f'EP {display(meta["episode"])} · {title} · v3 {display(v.get("score"))}</summary>']
    if reasons:
        body.append("<ul>" + "".join(f"<li>{h(reason)}</li>" for reason in reasons) + "</ul>")
    if v.get("caps"):
        body.append("<p>Score ceilings · " + h(v["caps"]) + "</p>")
    body.append(stage_details(meta, v, data))
    if v.get("initial") is not None:
        body.append(extra("Initial state evidence", v["initial"]))
    body.append(extra("Candidate, diagnostics and score metadata", trial))
    return "".join(body) + "</details>"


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

.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(155px,1fr));gap:14px;margin:24px 0}
.cards div{background:#1c405d;border-radius:10px;padding:12px;color:#dfedf6}
.cards b{display:block;color:white;font:600 28px/1.2 system-ui;font-variant-numeric:tabular-nums}
input{padding:9px 12px;font:inherit;border:1px solid #94abbf;border-radius:6px;width:min(100%,420px)}
output{margin:0 12px;font-size:14px}td:first-child{min-width:16ch}section{scroll-margin:1rem}
h3{font-size:16px;margin:16px 0 8px}code{color:#095955}header{overflow-wrap:anywhere}
@media(max-width:600px){section,header{padding:14px}.cards{grid-template-columns:1fr 1fr;gap:8px}}
@media print{.scroll,pre{max-height:none}nav,input,output{display:none}}
"""

FILTER = """
<script type="text/javascript">
const field = document.getElementById('filter');
const trials = Array.from(document.querySelectorAll('.trial'), node =>
    [node, node.textContent.toLowerCase()]);
function filterTrials() {
    let count = 0;
    const query = field.value.toLowerCase().trim();
    for (const [node, value] of trials) {
        node.hidden = !value.includes(query);
        if (!node.hidden) count++;
    }
    document.getElementById('matches').textContent = count + ' of ' + trials.length + ' trials';
}
field.addEventListener('input', filterTrials);
filterTrials();
</script>
"""


def save(root: Path, summary: dict):
    """Write a snapshot, preserving recorded verdicts and solver errors without rescoring."""
    root = Path(root)
    data = defaultdict(list)
    details = []
    for row in summary["rows"]:
        if row["verdict"].get("version") not in (None, "CRF-v3.1"):
            raise ValueError("Use normalized CRF-v3.1 verdicts only.")
        details.append(trial_details(row, data))
    trials = data["trials"]
    tests = summary.get("tests", [])
    data["groups"] = grouped(trials)
    data["shared"] = grouped([t for t in trials if t["split"] == "test" and t["episode"] in tests])
    absent = evidence(root, summary, data)
    answers = reviews(root, data)
    out = root / "report"
    out.mkdir(parents=True, exist_ok=True)
    for name, columns in EXPORTS.items():
        write_csv(out / (name + ".csv"), data[name], columns)

    task = summary["task"]
    subject = {17: "Button presses", 39: "Watch bands", 5: "Mug tree"}.get(task, "Replay fidelity")
    stats = {
        "Recorded trials": len(trials),
        "Kinematics verified": sum(t["verified"] is True for t in trials),
        "Replays accepted": sum(t.get("accepted") is True for t in trials),
        "Invalid trials": sum(t.get("status") == "invalid" for t in trials),
        "Independent physical checks": sum(d["independent"] is True for d in data["dimensions"]),
    }
    cards = "".join(f"<div><b>{value}</b>{title}</div>" for title, value in stats.items())
    links = "".join(f'<a download href="{name}.csv">{name.capitalize()} CSV</a>' for name in EXPORTS)
    registered = " · ".join(f"{key.capitalize()} {h(summary[key])}" for key in ("shots", "calibration", "tests")
                            if summary.get(key))
    test_groups = [group for group in data["groups"] if group["split"] == "test"]
    parts = [f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Real2Sim · Task {h(task)} · {subject}</title><style>{STYLE}</style></head><body><main>
<header><small>REAL2SIM / EVIDENCEREPLAY 10</small>
<h1>Task {h(task)} · {subject}</h1>{registered}
<div class="cards">{cards}</div>
<nav><a href="#decisions">Decisions</a><a href="#kinematics">Kinematics</a>
<a href="#dimensions">Score breakdown</a><a href="#groups">Trial groups</a>
<a href="#inspect">Inspect trials</a><a href="#evidence">Source evidence</a>
<a href="#downloads">CSV downloads</a></nav></header>""",
        """<section id="decisions"><h2>Trial decisions</h2>
<p><strong>CRF v3.1</strong> scores observed replay fidelity on a 0–1 scale. Acceptance requires
at least 0.80, valid inputs, supported source instructions and all mandatory checks.
A provisional result remains unsuccessful even when its score exceeds 0.80.</p>
<p><strong>Physical validation</strong> requires independent evidence about the modeled properties.
A close replay alone cannot establish that the physical coefficients are correct.
A dash marks an unreported value. Unknowns never count as verified.</p>
<p>CRF v2 is the normalized score on the same rollout as v3.1. Differences reflect scoring rules.
Historical runs using different robot trajectories cannot establish a change in fidelity.</p>""",
        table(trials, "id episode split owner status accepted score uncapped_score v2_score "
              "v2_accepted physical_status critical_failures caps gate_reasons"),
        """</section><section id="kinematics"><h2>Strict kinematic replay</h2>
<p>The protocol reads measured follower joints and gripper values from <code>observation.state</code>
at 30 Hz. Piecewise linear interpolation in joint space supplies 240 Hz physics for tasks 17 and 39,
and 480 Hz for task 05. Kinematic pads follow the imposed trajectory without added hold frames.</p>
<p>Errors are maxima. The protocol requires exact joint and gripper samples, position errors
within 0.01 mm and rotation errors within 0.005°. Verification checks playback against the prescribed motion.
Robot control, tracking under load and closed-loop behavior remain untested.</p>""",
        table(data["strict"], META + " " + STRICT),
        """</section><section id="dimensions"><h2>Seven score dimensions</h2>
<p>The uncapped score uses a weighted geometric mean of available dimensions.
Weights are geometry 10%, initial state 10%, contact 20%, motion 20%, dynamics 20%,
physical properties 15% and goal 5%. Credits and coverage range from 0 to 1.
Weight covered is the sum of available weights. Missing credits remain unknown.</p>
<p>A missed trigger or grasp scales the uncapped score by 0.49. Other failed interactions
use 0.69. Only the strongest interaction penalty applies. Remaining ceilings include 0.90 for
unverified physical properties, 0.75 for unverified initial states and zero for invalid trials.
Press stability can lower the ceiling further based on base drift and tilt.
The trial decisions table lists each applicable ceiling and critical failure.
Registered initial conditions can match the setup without independent confirmation.</p>""",
        table(data["dimensions"], "id episode " + " ".join(DIMENSIONS) +
              " coverage initial_status initial_coverage position_max_mm rotation_max_deg "
              "physical_status physical_coverage independent"),
        """</section><section id="groups"><h2>Trial groups</h2>
<p>Each group retains unsuccessful and invalid trials in its pass rate.
Paired means include only trials with both scores. The verified count refers to kinematics.
Calibration, repeat and physical sensitivity trials do not measure performance on new demonstrations.</p>"""]
    if test_groups:
        parts += ["<h3>All test panels</h3>", table(test_groups, GROUP),
                  "<h3>Common test episodes</h3>", table(data["shared"], GROUP)]
    else:
        parts.append("<p>No held-out results are recorded. Generalization remains untested.</p>")
    parts += ["<h3>Calibration, diagnostics and controls</h3>",
              table([g for g in data["groups"] if g["split"] != "test"], GROUP),
              """</section><section id="inspect"><h2>Inspect trial evidence</h2>
<p>Open a trial to see stage coverage, measurements, inputs and diagnostics.
Coverage counts probe values, including values outside tolerance. Clear covers only listed local checks.
Review flags optional issues. Global gates remain in the trial decision.</p>
<p>A non-event leaves a conditional measurement undefined and receives zero credit.
Missing required observations invalidate a trial. Absolute targets use a tolerance band.
Minimum and maximum targets are one-sided limits. Proxies provide indirect evidence.</p>
<p><label>Find a trial <input id="filter" type="search" placeholder="Episode, object, gate or trial ID"></label>
<output id="matches" for="filter" aria-live="polite"></output></p>""",
              *details, """</section><section id="evidence"><h2>Source evidence</h2>
<p>Availability counts observation windows by modality. A camera sample cannot confirm visibility
of the target. Joint effort alone cannot establish contact force.</p>"""]
    if absent:
        parts.append("<p>Episodes without evidence records · " + h(absent) + "</p>")
    parts.append(table(data["coverage"], EXPORTS["coverage"]))
    unknown = [r for r in data["evidence"] if r.get("status") != "available"]
    if unknown:
        parts += ["<details><summary>Unavailable or unreliable observations</summary>",
                  table(unknown, "episode stage object modality status reason source"), "</details>"]
    parts.append("</section><section><h2>Experiment inputs</h2>")
    if data["reviews"]:
        parts += [table(data["reviews"], "role round cited deferred parameters attempt resumed seconds"),
                  "<details><summary>Parameter references</summary>",
                  table(data["citations"], "role round parameter window stage object channel prior prediction measured"),
                  "</details>"]
    for key, title in (("roles", "Role assignments"), ("panels", "Episode panels"),
                       ("models", "Model parameters"), ("selected", "Calibration selections"),
                       ("freeze", "Freeze digest")):
        if key in summary:
            parts.append(extra(title, summary[key]))
    priors = read(root / "priors.json")
    if priors is not None:
        parts.append(extra("Parameter priors", priors))
    parts += [answers, '</section><section id="downloads"><h2>CSV downloads</h2><nav>',
              links, "</nav></section></main>", FILTER, "</body></html>"]
    (out / "index.html").write_text("".join(parts), encoding="utf-8")


def self_test():
    from tempfile import TemporaryDirectory
    with TemporaryDirectory() as d:
        root = Path(d)
        (root / "evidence").mkdir()
        (root / "evidence/99.json").write_text('{"records":[{"modality":"depth","status":"unreliable"}]}')
        probe = dict(id="yaw", stage="thread", value=None, required=True, within=False)
        verdict = dict(status="invalid", accepted=False, score=74., v2_score=93., uncapped_score=84.,
                       strict=dict(verified=True, frames=11, hz=480, substeps=160),
                       parts=dict(contact=.5, physical=None), coverage=.85, caps=dict(physical=90),
                       physical_validation=dict(status="unverified", independent=False, coverage=0.),
                       missing=["dynamics/yaw"], stages=dict(thread=dict(weight=2, probes=[probe])))
        error = dict(status="invalid", accepted=False, score=0, failed=["solver_error"], error="<script>")
        summary = dict(task=5, rows=[
            dict(id="a", owner="probe", episode=99, split="nominal", verdict=verdict),
            dict(id="=1+2", owner="probe", episode=100, split="nominal", verdict=error)])
        save(root, summary)
        folder = root / "report"
        html = (folder / "index.html").read_text()
        assert "&lt;script&gt;" in html and "dynamics/yaw" in html and "<script>" not in html
        assert "observation.state" in html and "Generalization remains untested" in html
        for file, column, expected in [("stages", "status", "missing"), ("coverage", "unreliable", "1"),
                                       ("probes", "trial", "a"), ("groups", "paired", "1"),
                                       ("groups", "v3_paired", "74.0"), ("dimensions", "physical", ""),
                                       ("strict", "verified", "True")]:
            with (folder / (file + ".csv")).open() as f:
                assert next(csv.DictReader(f))[column] == expected
        with (folder / "strict.csv").open() as f:
            rows = list(csv.DictReader(f))
            assert len(rows) == 2 and rows[1]["verified"] == "" and rows[1]["id"] == "'=1+2"
        # A measured non-event fails its gate. It is distinct from a missing channel.
        verdict.update(status="provisional", missing=[], conditional_missing=["dynamics/yaw"],
                       critical_failures=["thread_grasp_valid"], failed=["dynamics/yaw"])
        save(root, dict(task=5, rows=summary["rows"][:1]))
        with (folder / "probes.csv").open() as f:
            assert next(csv.DictReader(f))["check"] == "non-event"
        with (folder / "stages.csv").open() as f:
            stage = next(csv.DictReader(f))
            assert stage["status"] == "failed" and float(stage["probe_coverage"]) == 0.
    print("Report self-test passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.root and not args.self_test:
        save(args.root, read(args.root / "summary.json"))
    else:
        self_test()
