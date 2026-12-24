"""Self-contained interactive inspection of measured trials, no server or external script."""
from html import escape
import json
from tools.study_report import reasons,seq


def render(report,sets,steps):
    data=[]
    titles={"calibration":"Selected calibration","all_tests":"All held out","common":"Common seven",
            "direct":"Raw leader action","measured":"Measured follower","fixed_bank":"Same four candidates"}
    for (name,k,rows),stats in zip(sets,report["summary"],strict=True):
        data.append(dict(label=f'{titles[name]}   ·   K = {k}',name=name,k=k,stats=stats,rows=[
            dict(id=r["id"],ep=r["episode"],score=r["score"],ok=r["accepted"],why=reasons(r),
                 f1=r.get("contact_f1",0),drift=r.get("base_drift_mm"),issued=seq(r.get("issued",[])),
                 obs=seq(r.get("observed",[])),sim=seq(r.get("simulated",[])),steps=steps[r["id"]])
            for r in rows]))
    payload=json.dumps(dict(groups=data,paired=report["paired"]),allow_nan=False,separators=(",",":")).replace("<",r"\u003c")
    models="\n".join(f"K = {k}    {json.dumps(m,sort_keys=True)}" for k,m in report["selected"].items())
    bank=report["fixed_bank_selected"]
    if bank:
        models+="\nSame-bank choices by K    "+json.dumps(bank,sort_keys=True)+"    (0 denotes nominal)"
    return PAGE.replace("@@PAYLOAD@@",payload).replace("@@MODELS@@",escape(models)).replace(
        "@@FREEZE@@",report["freeze_sha256"]).replace("@@PROTOCOL@@",report["protocol_sha256"]).replace(
        "@@N@@",str(report["solves"]))


PAGE="""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Press by Number · Real2Sim study</title>
<style>
*{box-sizing:border-box}body{margin:0;font:15px/1.5 system-ui,sans-serif;color:#172d3d;background:#f1f5f6}
main{max-width:1120px;margin:auto;padding:24px 16px 48px}header{padding:28px 5px 14px}
.tag{font-size:12px;letter-spacing:.14em;font-weight:700;color:#06645e}
h1{font-size:clamp(30px,5vw,48px);line-height:1.15;margin:12px 0 6px;letter-spacing:-.04em}
h2{font-size:21px;margin:2px 0 12px;letter-spacing:-.02em}h3{font-size:17px;margin:0}
p{max-width:88ch;margin:9px 0;color:#475c6f}
section,.cell{background:white;border:1px solid #dce6e8;border-radius:13px;padding:20px;margin-top:16px}
select,button{font:inherit;color:#12344b;border:1px solid #bfd2d9;background:#fff;border-radius:7px;padding:8px 12px;cursor:pointer}
button{color:#105b59;font-weight:bold;padding:4px 10px}
.bar,.stack{display:flex;gap:12px;flex-wrap:wrap;align-items:center;justify-content:space-between}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px}
.cell{background:#122e42;color:#ebf9fa;border-color:#122e42}.cell b{font-size:29px;display:block;font-weight:600}
.cell small{color:#a4ccd4;font-weight:600}.scroll{overflow:auto}table{width:100%;border-collapse:collapse;white-space:nowrap;font-variant-numeric:tabular-nums}
td,th{padding:9px;text-align:right;border-bottom:1px solid #e3ecee}th{font-size:12px;color:#4a6170}
td:first-child,th:first-child{text-align:left}tr.pick{background:#e1f4f0}
.good{color:#026356}.warn{color:#a64121}.muted{color:#596b76;font-size:13px}
code,pre{font:14px/1.54 ui-monospace,monospace;overflow-wrap:anywhere;white-space:pre-wrap}
.series{letter-spacing:.13em}.track{display:inline-block;width:108px;background:#dae4eb;position:relative;margin:0 10px;height:8px;border-radius:4px}
.track:after{content:"";position:absolute;height:16px;top:-4px;left:45%;width:1px;background:#23313c}
.track i{display:block;height:100%;border-radius:4px;background:#187d74}.track i.low{background:#d16840}
summary{cursor:pointer;font-weight:bold}.tiny{font-size:12px}#pair td{padding:7px 12px}.pill{display:inline-block;background:#e4eeef;border-radius:5px;padding:3px 7px;margin:3px}
</style></head><body><main>
<header><div class="tag">REAL2SIM  /  ROBODOJO TASK 17  /  ISAAC PHYSX</div>
<h1>Press by Number</h1><p>Ten recorded demonstrations. Three independent modeling budgets. @@N@@ physical trials including controls. The primary evaluation uses three calibration episodes and seven held-out episodes.</p></header>
<div class="bar"><h2>Episode outcomes</h2><select id="group" aria-label="Split and control"></select></div>
<div class="cards" id="cards"></div>
<section><div class="scroll"><table><thead><tr><th>Episode</th><th>CRF / 100</th><th>Contact F1</th><th>Drift mm</th><th>Observed attempts</th><th>Simulated triggers</th><th>All gates</th></tr></thead><tbody id="cases"></tbody></table></div>
<p class="muted">Select an episode to inspect each press. L = left count, M = middle count, C = confirm. Observed attempts come from measured load peaks near a cap. The real device does not provide switch labels.</p></section>
<section id="panel"></section>
<section><h2>Same seven episodes across budgets</h2><p>Each row compares one held-out motion. The difference is K = 3 minus K = 1 in CRF points. The two command controls share the frozen K = 3 physics.</p>
<div class="scroll"><table id="pair"><thead><tr><th>Episode</th><th>K = 1</th><th>K = 2</th><th>K = 3</th><th>Difference</th><th>Raw action</th><th>Measured</th></tr></thead><tbody id="paired"></tbody></table></div></section>
<section><h2>All panels</h2><div class="scroll"><table><thead><tr><th>Evaluation</th><th>Pass</th><th>Sequence matches</th><th>Mean CRF</th><th>Min CRF</th><th>Contact F1</th><th>Errors</th></tr></thead><tbody id="panels"></tbody></table></div>
<p class="muted">Sequence matches use the observed press attempts. A full pass requires CRF ≥ 80, all mandatory checks, complete source evidence and the instructed sequence. Missing solver outcomes count as zero. A high mean cannot override a failed gate.</p></section>
<section><details><summary>Controls, limitations and frozen parameters</summary>
<p>The shared mapping blends 60% of downward leader–follower TCP displacement near the surface, capped at 11 mm. Each modeling session proposed three alternatives. The shared bank analysis reuses the K = 1 options to remove between-session proposal differences. Different full test panels have different denominators.</p>
<p>The task adapter was developed earlier. Button geometry comes from the SDK. Passive digit strokes are approximate. Positions use first-frame evidence. This study measures replay transfer within one task, with no policy training or real robot deployment.</p>
<pre>@@MODELS@@</pre><pre class="tiny">Protocol SHA-256    @@PROTOCOL@@
Freeze SHA-256      @@FREEZE@@</pre></details></section></main>
<script>
const data=@@PAYLOAD@@, $=id=>document.getElementById(id), n=(x,d=2)=>x==null?"—":x.toFixed(d),
  f=x=>n(x,3), signed=x=>(x>0?"+":"")+f(x), safe=x=>String(x).replaceAll("&","&amp;").replaceAll("<","&lt;").replaceAll(">","&gt;");
const groups=data.groups;
function table(id,rows){$(id).innerHTML=rows.map(c=>"<tr>"+c.map(x=>"<td>"+x+"</td>").join("")+"</tr>").join("")}
$("group").innerHTML=groups.map((g,i)=>'<option value="'+i+'">'+g.label+'</option>').join("");
function choose(i){
 const row=groups[+$("group").value].rows[i];
 [...$("cases").children].forEach((tr,j)=>tr.classList.toggle("pick",j===i));
 $("panel").innerHTML='<div class="bar"><h2>Episode '+row.ep+' · Press windows</h2><code>Instruction   '+row.issued+'</code></div>'+
 '<p>'+(row.why.map(x=>'<code class="pill warn">'+safe(x)+'</code>').join(" ")||'<strong class="good">All checks passed</strong>')+'</p>'+
 '<div class="scroll"><table><thead><tr><th>Press</th><th>Arm and cap</th><th>Real peak</th><th>Sim contacts at frame</th><th>Peak stroke mm</th><th>Trigger</th></tr></thead><tbody id="windows"></tbody></table></div>'+
 '<p class="muted">The tick marks the 2.7 mm activation threshold. A new trigger requires release to 0.8 mm or below. Contacts use impulse-weighted times in 30 Hz video frames. Windows are evaluated after the physical solve.</p>';
 table("windows",row.steps.map(s=>[s.stage,s.expected_pair,s.frame,
  s.contacts.map(c=>safe(c[0])+" · "+n(c[1],1)).join(", ")||"—",
  n(s.max_stroke_mm)+'<span class="track"><i class="'+(s.max_stroke_mm<2.7?"low":"")+'" style="width:'+Math.max(0,Math.min(100,s.max_stroke_mm/6*100))+'%"></i></span>',
  '<strong class="'+(s.correct_trigger?"good":"warn")+'">'+(s.triggers||"miss")+'</strong>']));
}
function view(){
 const g=groups[+$("group").value],s=g.stats;
 $("cards").innerHTML=[["Passed all gates",s.accepted+" / "+s.episodes],["Mean CRF",n(s.crf_mean)],["Contact F1",f(s.contact_f1)],["Exact sequences",s.exact_observed+" / "+s.episodes],["Triggers / attempts",s.simulated_events+" / "+s.measured_events]].map(x=>'<div class="cell"><small>'+x[0]+'</small><b>'+x[1]+'</b></div>').join("");
 table("cases",g.rows.map((r,i)=>['<button onclick="choose('+i+')">#'+r.ep+'</button>',n(r.score),f(r.f1),n(r.drift),
 '<code class="series">'+r.obs+'</code>','<code class="series '+(r.sim===r.obs?"good":"warn")+'">'+(r.sim||"—")+'</code>',
 r.ok?'<b class="good">PASS</b>':'<b class="warn">FAIL</b>']));
 choose(0);
}
table("paired",data.paired.map(q=>["#"+q.episode,f(q.common_k1),f(q.common_k2),f(q.common_k3),signed(q.delta_k3_k1),f(q.direct_k3),f(q.measured_k3)]));
table("panels",groups.map((g,i)=>{let s=g.stats;return ['<button onclick="show('+i+')">'+g.label+'</button>',s.accepted+"/"+s.episodes,s.exact_observed+"/"+s.episodes,n(s.crf_mean),n(s.crf_min),f(s.contact_f1),s.errors]}));
function show(i){$("group").value=i;view();window.scrollTo(0,0)}
$("group").onchange=view;show(groups.findIndex(g=>g.name==="common"&&g.k==="3"));
</script></body></html>"""
