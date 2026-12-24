"""Render the audited study as an offline, self-contained HTML report."""
from html import escape
from tools.study_report import seq,reasons

NAMES={"direct":"Raw action","measured":"Measured follower","replay":"Adapted action"}


def fmt(n):
    return "—" if n is None else f"{n:.2f}"


def table(columns,rows):
    s='<div class="scroll"><table><thead><tr>'
    s+=''.join('<th>'+escape(c)+'</th>' for c in columns)+'</tr></thead><tbody>'
    for cells in rows:
        s+='<tr>'+''.join('<td>'+str(v)+'</td>' for v in cells)+'</tr>'
    return s+'</tbody></table></div>'


def badge(ok):
    return '<b class="pass">Pass</b>' if ok else '<b class="fail">Fail</b>'


def heading(title,hint=""):
    return '<h2>'+escape(title)+'</h2>'+(f'<p>{escape(hint)}</p>' if hint else "")


def episode(r,presses):
    reason=', '.join(map(str,reasons(r))) or "All checks passed"
    detail=[]
    for step in presses:
        hits=", ".join(f"{escape(pair)} · {t:.1f}" for pair,t in step["contacts"])
        stroke=step["max_stroke_mm"]
        bar=f'<meter value="{max(0,stroke)}" min="0" max="6" low="2.7" optimum="5"></meter>'
        detail.append([step["stage"],step["expected_pair"],step["frame"],hits or "—",bar+" "+fmt(stroke),
                       step["triggers"] or "—",badge(step["correct_trigger"])])
    head=f'<b>#{r["episode"]}</b> · CRF {fmt(r["score"])} · {badge(r["accepted"])}'
    s='<details><summary>'+head+'</summary><p>'+escape(reason)+'</p>'
    if not r.get("error"):
        s+=('<div class="series">'+"".join(f'<div>{name}<code>{seq(r[k]) or "—"}</code></div>' for k,name in
             (("issued","Instruction"),("observed","Load peaks"),("simulated","Simulated")))+"</div>")
        s+=table(["Press","Arm and cap","Real frame","Simulated contact frame","Travel mm","Triggered","Window"],detail)
    return s+'</details>'


def render(v,groups,steps):
    primary=v["primary"]
    p=v["summary"][0]
    s=HEADER+f'''<div class="eyebrow">AUTO REAL2SIM &nbsp; / &nbsp; TASK 17 &nbsp; / &nbsp; ISAAC PHYSX</div>
<h1>Independent experts &amp; joint calibration</h1>
<p class="lede">Press by Number · {v["sessions"]} Codex threads · {v["turns"]} turns · {v["solves"]} physical trials</p>
<div class="cards">'''
    for title,value in [("Primary replay",NAMES[v["control"]]),("Held-out passes",f'{p["accepted"]} / {p["episodes"]}'),
                        ("Correct windows",f'{p["correct_windows"]} / {p["expected_windows"]}'),("Mean CRF",fmt(p["crf_mean"]))]:
        s+=f'<div><small>{title}</small><strong>{value}</strong></div>'
    s+='</div><section>'+heading("Which agent owns the model?","Choose a calibration budget to inspect the exact evidence and the selected model. A second turn reuses the same thread.")
    s+='<nav>'
    for k in v["shots"]:
        s+=f'<button data-k="{k}" onclick="pick({k})">{k}-shot</button>'
    s+='</nav>'
    experts=[r for r in v["roles"] if r["agent"].startswith("expert-")]
    for k in v["shots"]:
        name=v["graph"]["final"][str(k)]
        holder=next(x for x in v["roles"] if x["agent"]==name)
        s+=f'<div class="budget" id="k{k}"><div class="flow"><div class="column">'
        for e in experts[:k]:
            s+=f'<div class="node">#{e["episodes"][0]} &nbsp;·&nbsp; {e["agent"]} <small>CRF {e["avg_crf"]:.2f}</small></div>'
        s+='</div><span>→</span>'
        if k>1:
            s+=f'<div class="node high">{name}<small>Joint replays on {k} episodes</small></div><span>→</span>'
        s+=f'<div class="node">Frozen K = {k}<small>Winner · {holder["origin"]}</small></div><span>→</span>'
        s+=f'<div class="node">{10-k} tests<small>Fixed parameters</small></div></div>'
        if k==1:
            s+='<p>The single expert owns the final model directly. Zero master sessions.</p>'
        rows=[]
        for r in v["ranking"]:
            if r["k"]==k:
                values=[r["origin"],r["passes"]," / ".join(fmt(score) for score in r["scores"]),fmt(r["mean"]),
                        f'{r["base_mass"]*1000:.1f}',f'{r["cap_mass"]*1000:.1f}',r["base_mu"],r["cap_mu"],
                        r["stiffness"],r["damping"]]
                rows.append([f'<strong class="selected">{x}</strong>' if r["selected"] else x for x in values])
        ids=" / ".join("#"+str(ep) for ep in holder["episodes"])
        s+=table(["Candidate","Passes",ids,"Mean","Base g","Cap g","Base μ","Cap μ","N/m","N·s/m"],rows)
        s+='<p>Teal marks the frozen candidate. Ranking uses passes, mean CRF, minimum CRF and proposal order. R1.2 means the second proposal from the first turn.</p>'
        if k>1:
            s+='<p>The master received per-object histories, including failed proposals, and the cross-replay of each local winner. The best local candidate remains eligible.</p>'
        for role in (experts[:k]+([holder] if k>1 else [])):
            s+=f'<details><summary>{role["agent"]} &nbsp;·&nbsp; Modeling evidence</summary>'
            for j,a in enumerate(role["rounds"],1):
                s+=f'<h3>Round {j}</h3><p>{escape(a["rationale"])}</p>'
                for key in ("base","cap","drive"):
                    s+=f'<p><b>{key.capitalize()}</b> &nbsp; {escape(a["evidence"][key])}</p>'
            s+='</details>'
        s+='</div>'
    s+='</section><section>'+heading("Evaluation panels","Common seven uses the same episodes for every budget. Additional command controls use the highest-budget frozen physics.")
    labels={"all_tests":"All tests","calibration":"Calibration","common":"Common seven"}
    rows=[]
    areas=[]
    for i,((group,k,records),stats) in enumerate(zip(groups,v["summary"],strict=True)):
        title=labels.get(group) or NAMES[group.removeprefix("control_")]
        name=f'{title} · K = {k}'
        rows.append([f'<button class="link" onclick="panel({i})">{name}</button>',
                     f'{stats["accepted"]} / {stats["episodes"]}',fmt(stats["crf_mean"]),
                     f'{stats["contact_f1"]:.3f}',f'{stats["correct_windows"]} / {stats["expected_windows"]}',
                     stats["exact_observed"],fmt(stats["drift_max_mm"]),stats["errors"]])
        cases=table(["Episode","CRF","Contact F1","Drift mm","Observed","Simulated","All gates"],
                  [[f'#{r["episode"]}',fmt(r["score"]),fmt(r.get("contact_f1")),fmt(r.get("base_drift_mm")),
                    '<code>'+seq(r.get("observed",[]))+'</code>','<code>'+(seq(r.get("simulated",[])) or "—")+'</code>',
                    badge(r["accepted"])] for r in records])
        areas.append(f'<div class="panel" id="p{i}"><h2>{name}</h2>'+cases+
            '<p>Expand an episode for press-level measurements. L = left, M = middle, C = confirm. A trigger requires 2.7 mm of travel. Release requires a return to 0.8 mm or below.</p>'
            +''.join(episode(r,steps[r["id"]]) for r in records)+'</div>')
    s+=table(["Panel","Pass","CRF","Contact F1","Correct windows","Exact sequences","Worst drift mm","Errors"],rows)
    s+='</section><section id="detail">'+''.join(areas)+'</section><section>'
    s+=heading("Common test episodes","CRF on the same initial recordings, with no test-driven parameter changes.")
    s+=table(["Episode"]+[f'K = {k}' for k in v["shots"]],[
        ["#"+str(q["episode"])]+[fmt(q["common_k"+str(k)]) for k in v["shots"]] for q in v["paired"]])
    s+='''</section><section><h2>Scope and provenance</h2>
<p>Real attempts use follower effort peaks near the target. Hardware switch labels are unavailable. The source of episode 196 has eight supported presses for nine requested events. It stays in the denominator. A complete pass requires all mandatory checks, supported instructions, the correct sequence and CRF ≥ 80.</p>
<p>This panel was also used in an earlier pilot. The results are a repeated-panel diagnostic. Physical coefficients are fitted estimates. All three bases and caps share a mechanism, with a separate free body and measured initial location for each button. The SDK supplies the meshes. Passive marker strokes are approximations.</p>'''
    s+='<code>Registration &nbsp; '+v["protocol_sha256"]+'</code><br><code>Freeze &nbsp; '+v["freeze_sha256"]+'</code></section>'
    return s+FOOT.replace("INITIAL",str(primary))


HEADER="""<!doctype html><html lang="en"><meta charset="utf-8"><title>Task 17 · Joint calibration</title>
<meta name="viewport" content="width=device-width,initial-scale=1"><style>
*{box-sizing:border-box}body{margin:0;background:#eef3f4;color:#183142;font:15px/1.55 system-ui,sans-serif}
main{max-width:1210px;margin:42px auto;padding:0 18px}h1{font-size:clamp(27px,4vw,46px);line-height:1.13;letter-spacing:-.042em;margin:12px 0}
h2{font-size:22px;margin:0 0 8px;letter-spacing:-.018em}h3{margin:20px 0 6px}
p{color:#466174;max-width:98ch;margin:8px 0 14px}.lede{font-size:17px}.eyebrow{font-size:12px;letter-spacing:.13em;font-weight:700;color:#087161}
.cards{display:grid;gap:14px;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));margin:22px 0}.cards div{background:#102f40;color:#fff;padding:17px 20px;border-radius:14px}
.cards strong{font-size:26px;display:block;margin-top:4px}.cards small{color:#afcfdb}
section{background:white;border:1px solid #dfe8ec;border-radius:15px;padding:22px;margin:15px 0}
nav{display:flex;gap:8px}button{font:inherit;cursor:pointer;border:1px solid #b8cdd4;background:white;border-radius:7px;color:#145968;font-weight:610;padding:6px 15px}
button.on,.node.high{background:#116d64;color:white;border-color:#116d64}.flow,.series{display:flex;flex-wrap:wrap;gap:15px;align-items:center;padding:15px 0}
.node,.series div{padding:10px 16px;background:#edf4f4;border-radius:8px;font-size:15px;font-weight:650}
.column{display:grid;gap:5px}.node small,.series code{display:block;font-weight:450}.flow span{font-size:24px;color:#72939c}
.scroll{overflow:auto;margin:12px 0 16px}table{border-collapse:collapse;width:100%;white-space:nowrap;font-variant-numeric:tabular-nums}
th,td{text-align:right;font-size:14px;border-bottom:1px solid #dfebec;padding:9px 8px}th{font-size:12px;color:#536d80}
td:first-child,th:first-child{text-align:left}.selected,.pass{color:#007363}.fail{color:#b34125}
.link{font-size:14px;border:none;padding:4px 0;text-decoration:underline;text-underline-offset:4px}
details{border-top:1px solid #dbe5ea;padding:10px 0}summary{cursor:pointer;font-weight:550}
code{font-size:13px;overflow-wrap:anywhere}meter{width:92px;vertical-align:middle;margin-right:8px}
@media(max-width:650px){main{padding:0 9px;margin:18px auto}section{padding:14px}.flow span{display:none}}
</style><main>"""
FOOT="""</main><script>
function pick(k){document.querySelectorAll('.budget').forEach(e=>e.hidden=e.id!=='k'+k);
document.querySelectorAll('[data-k]').forEach(e=>e.classList.toggle('on',+e.dataset.k===k))}
function panel(i,move=true){document.querySelectorAll('.panel').forEach(e=>e.hidden=e.id!=='p'+i);
if(move)document.getElementById('detail').scrollIntoView({behavior:'smooth'})}
pick(INITIAL);panel(0,false);
</script></html>"""
