"""Inspectable reports. Failed calls stay in the denominator. No best-of selection."""
import csv
from collections import defaultdict
from html import escape
from pathlib import Path
from statistics import fmean

from .io import write

FIELDS = ["case", "condition", "repeat", "backend", "control", "score", "accepted",
          "coverage", "assets", "contact_f1", "response", "interaction", "protection", "goal",
          "tcp_peak_mm", "tcp_rms_mm", "tcp_peak_deg", "max_gap_change_mm",
          "edited_fraction_vs_follower", "command_sha256", "calls", "tokens", "tool_events",
          "seconds", "solve_and_extract_s", "issues"]


def flat(row):
    out = {**row.get("diagnostics", {}), **row, **row.get("parts", {})}
    problems = ([row["error"]] if row.get("error") else
                row["invalid"]+row["missing"]+row["failed"]+
                (["threshold"] if row["score"] < row["pass_at"] else []))
    out["issues"] = ", ".join(dict.fromkeys(problems))
    return {k: out.get(k) for k in FIELDS}


def summary(rows):
    by_group, hashes = defaultdict(lambda: defaultdict(list)), defaultdict(set)
    for r in rows:
        by_group[r["condition"], r["control"]][r["case"]].append(r)
        if not r["error"]:
            hashes[r["case"], r["control"]].add(r["diagnostics"]["command_sha256"])
    if any(len(v) != 1 for v in hashes.values()):
        raise ValueError("Different robot commands within a fixed case/control stratum")
    table = []
    for (condition, control), cases in by_group.items():
        trials = [r for group in cases.values() for r in group]
        def macro(k):
            return fmean(fmean(r[k] for r in g) for g in cases.values())
        table.append(dict(condition=condition, control=control, cases=len(cases), runs=len(trials),
                          macro_crf=macro("score"), macro_pass=macro("accepted"),
                          mean_coverage=macro("coverage"), execution_failures=sum(
                              bool(r["error"]) for r in trials)))
    return table


def fmt(x):
    if x is None:
        return "—"
    if isinstance(x, float):
        return f"{x:.3f}"
    if isinstance(x, list):
        return "["+", ".join(map(fmt, x))+"]"
    return escape(str(x))


def table(head, items):
    return ("<div class=scroll><table><thead><tr>"+"".join(f"<th>{fmt(h)}</th>" for h in head)
            +"</tr></thead><tbody>"+"".join("<tr>"+"".join(f"<td>{fmt(x)}</td>" for x in item)
              +"</tr>" for item in items)+"</tbody></table></div>")


def html(rows, aggregate, origin, receipt):
    parts = ['''<!doctype html><html lang=en><meta charset=utf-8>
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Contact–Response Fidelity</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f4f5f0;color:#172935;font:15px/1.6 system-ui,sans-serif}
main{max-width:1240px;margin:auto;padding:4vh 3vw}h1{font-size:clamp(28px,5vw,52px);line-height:1.1;margin:.35em 0}
h2{margin:1.5em 0 .35em}p{max-width:84ch}small{color:#425764;overflow-wrap:anywhere}
header{border-top:6px solid #086755;padding:18px 0}header b{letter-spacing:.12em}
.scroll{overflow:auto}table{width:100%;border-collapse:collapse;background:white;font-variant-numeric:tabular-nums}
th,td{padding:10px;text-align:left;border-bottom:1px solid #dae2e0;white-space:nowrap}
th{background:#e5ecea;font-size:13px}td:last-child{white-space:normal}
summary{cursor:pointer;font-weight:650;padding:14px 6px;overflow-wrap:anywhere}
details{margin:12px 0;background:white;border:1px solid #cad7d4;border-radius:9px;padding:0 15px 10px}
details details{border:0;padding:0} .ok{color:#03624d}.fail{color:#a13617}
meter{width:135px;margin:0 15px;accent-color:#126f60}
select{font:inherit;padding:7px 9px;margin-right:12px;border:1px solid #8fa39d;border-radius:5px}
code{overflow-wrap:anywhere}td{max-width:52ch} td:last-child{min-width:10ch}
</style><main><header><b>REAL2SIM / DEVELOPMENT</b><h1>Contact–Response Fidelity</h1>''',
        f"<p>CRF-v1 · {escape(origin)} · {len(rows)} runs. No held-out or hardware claim.</p>",
        "<p>Compare physics variants only within the same case and command stream. "
        "The score measures agreement with this demonstration. A changed action is a sensitivity test. "
        "A high score can fail mandatory checks.</p></header>",
        "<h2>Condition means</h2><p>Equal case weights after averaging repeats. Execution failures count as zero.</p>",
        table(["Condition", "Control", "Cases", "Runs", "CRF / 100", "Pass rate", "Coverage", "Errors"],
              [v.values() for v in aggregate]),
        "<h2>Runs</h2><p>TCP is the tool center point. Distances compare executed motion with follower FK. "
        "Open each row for evidence and unsatisfied requirements.</p>",
        '<label>Case <select id="case"><option value="">All</option>'+
        "".join(f'<option>{fmt(k)}</option>' for k in sorted(set(r["case"] for r in rows)))+'</select></label>'
        '<label><input type="checkbox" id="failed"> Show failures only</label>']
    for r in rows:
        x = flat(r)
        text, cls = ("PASS", "ok") if r["accepted"] else ("FAIL", "fail")
        parts.append(f'<details class="run {cls}" data-case="{fmt(r["case"])}"><summary>'
                     f'{fmt(r["id"])} · {text} <meter min=0 max=100 value="{r["score"]}"></meter>'
                     f'{r["score"]:.2f} / 100 · {fmt(r["control"])} · TCP peak {fmt(x["tcp_peak_mm"])} mm</summary>')
        if x["issues"]:
            parts.append("<p>Unmet checks · "+fmt(x["issues"])+"</p>")
        if not r["error"]:
            parts.append(table(["Assets","Contact F1","Response","Paired","Protection","Goal","Coverage","TCP RMS mm","TCP peak °","Gap Δ mm","Tokens"],
                [[x[k] for k in ["assets","contact_f1","response","interaction","protection","goal","coverage",
                                "tcp_rms_mm","tcp_peak_deg","max_gap_change_mm","tokens"]]]))
            parts.append("<h3>Contact and response</h3>"+table(
                ["Stage","F1","Time","Response","Paired","Reference","Simulation"],
                [[s["id"], s["contact"]["f1"], s["contact"]["timing"], s["response"],
                  s["interaction"], s["reference"], s["observed"]] for s in r["stages"]]))
            if r.get("view_diagnostic"):
                status=r["view_diagnostic"]
                parts.append("<p>Separate RTX wrist diagnostic · "+fmt(status["view_status"])+
                             " · bright fraction "+fmt(status.get("fraction_bright"))+
                             " · see projection/projection.png beside the score file</p>")
            evidence=r["diagnostics"]
            if "grasps" in evidence:
                parts.append("<h3>Grip evidence</h3><p>Contact source · "+fmt(evidence["contact_granularity"])+
                    ". The maximum of the per-finger P95 witness distances measures consistency with a surface. "
                    "It is not the physical distance between two bodies.</p>")
                parts.append(table(["Stage","Part","Both","Correct part","Opposed","Dropout ms","Wrong pinch ms",
                                    "Peak lift mm","Opening mm","Witness P95 mm","Other item IDs"],
                    [[v["id"],v["expected_part"],v["dual_any_fraction"],v["dual_part_fraction"],
                      v["opposed_fraction"],v["longest_dropout_ms"],v.get("other_pinch_ms"),
                      v["peak_lift_mm"],v["carry_width_mm"],v.get("surface_p95_mm"),
                      list(v.get("other_pinches",{}))] for v in evidence["grasps"]]))
                parts.append(table(["Case","Colliders","Total g","Static pair (pad 11)","Side","Coverage",
                                    "P95 excess mm","P95 deficit mm","Fraction over 1 mm"],
                    [[k,v["collider_count"],v["total_mass_g"],v["effective_pairs"]["11"]["static"],side,
                      t["coverage"],t["excess_p95_mm"],t["deficit_p95_mm"],t["over_1mm"]]
                      for k,v in evidence["asset_audit"].items() for side,t in v["sections"].items()]))
                sat=evidence.get("cooked_contact",{}).get("pairs",{})
                if sat:
                    parts.append("<h3>Cooked contact shapes</h3>"+table(
                        ["Pair","Sample count","SAT median mm","Reported median mm","Pad witness P95 mm"],
                        [[k,v["samples"],v["median_signed_projection_mm"],v["median_reported_separation_mm"],
                          v["p95_pad_witness_mm"]] for k,v in sat.items()]))
            parts.append("<details><summary>Asset, motion and guard details</summary>"+table(
                ["Group","Check","Target","Observed","Error","Direction °","Credit","Within","Source"],
                [[v["group"],v["id"],v["target"],v["observed"],v["error"],v.get("direction_deg"),
                  v["credit"], v["within"],v["source"]] for v in r["rules"]])+"</details>")
            parts.append("<small>Command SHA-256 · "+fmt(x["command_sha256"])+"</small>")
        parts.append("</details>")
    parts.append("<p><small>Receipt · "+fmt(receipt)+"</small></p></main>"+'''
<script>
const pick=document.getElementById('case'), fail=document.getElementById('failed');
function refresh(){document.querySelectorAll('.run').forEach(d=>
  d.hidden=!!((pick.value && d.dataset.case!==pick.value)||(fail.checked && d.classList.contains('ok'))))}
pick.onchange=fail.onchange=refresh;
</script></html>''')
    return "\n".join(parts)


def report(out, rows, receipt, origin):
    dest = Path(out)/"report"
    dest.mkdir()
    stats = summary(rows)
    write(dest/"results.json", dict(origin=origin, split="development", receipt=receipt,
                                    summary=stats, runs=rows))
    for name, records in [("runs", list(map(flat, rows))), ("summary", stats)]:
        with (dest/(name+".csv")).open("x", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0]))
            writer.writeheader()
            for record in records:
                writer.writerow({k: "'"+v if isinstance(v, str) and v.startswith(("=", "+", "-", "@"))
                                 else v for k,v in record.items()})
    (dest/"index.html").write_text(html(rows, stats, origin, receipt), encoding="utf-8")
    for row in rows:
        print(f"{row['id']:<38} {row['score']:6.2f}  "
              f"{'PASS' if row['accepted'] else 'FAIL'}  {row['error'] or ''}")
    print("Report", dest/"index.html")
