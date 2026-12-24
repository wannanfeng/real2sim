"""Assemble verified local reports. No model transport or raw vendor files are included."""
import argparse
import csv
import json
from collections import Counter
from html import escape as h
from pathlib import Path
from shutil import copyfile,copytree
from experiments.io import ROOT,load,write,digest,sha
from v13.viewer import save

TEMPLATE="""<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>Measured replay · Review set</title>
<style>
:root{color:#15313c;background:#eff3f4;font:15px/1.5 system-ui,sans-serif}
*{box-sizing:border-box}body{margin:0}header{background:#102b36;color:white}header div,main{max-width:1320px;margin:auto;padding:28px 4vw}
h1{font-size:clamp(26px,4vw,40px);line-height:1.12;letter-spacing:-.03em;margin:6px 0 12px}
p{margin:6px 0}header p{color:#c4d9dc}small{color:#72dbca;font-weight:650;letter-spacing:.14em}
h2{font-size:20px;letter-spacing:-.025em;margin:0 0 4px}main>p{color:#516975}a{color:#036680;text-decoration-thickness:1px;text-underline-offset:3px}
span{display:inline-block;background:#f7e7db;border-radius:6px;font-size:13px;padding:3px 7px;font-weight:600;color:#943315}
span.ok{background:#d2f1e6;color:#146042}
section{display:grid;grid-template-columns:1.35fr 1fr;gap:24px;margin-bottom:30px}article,.wrap{background:white;border:1px solid #d9e2e6;border-radius:12px;overflow:auto}article{padding:20px}
article p{margin:10px auto;color:#4d666f}video{background:#112534;border-radius:12px;width:100%;align-self:start}
.wrap{margin:14px 0 28px}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}th,td{padding:14px 12px;border-top:1px solid #e2e8ea;text-align:left;font-size:14px}th{font-size:12px;letter-spacing:.025em;white-space:nowrap;text-transform:uppercase;background:#f7fafa;border:none}
td:nth-child(1){font-weight:600}td:not(:first-child){white-space:nowrap}a:hover{color:#071b23}footer{font-size:13px;color:#4a6570}
@media(max-width:820px){section{grid-template-columns:1fr;gap:12px}header div,main{padding:20px 4vw}td,th{padding:10px}}
</style>
<header><div><small>REAL2SIM &nbsp; / &nbsp; 13 &nbsp; / &nbsp; DEVELOPMENT RECORDS</small><h1>Object-level repair review</h1>
<p>Recorded follower at 30 Hz · Dynamic objects in PhysX · Independent numerical checks</p></div></header>
<main><section><video controls muted preload=metadata poster="preview.jpg" src="comparison.mp4"></video><article><h2>Read a trial from contact to release</h2>
<p>The video shows the selected Task 17 episode 159 environment. The ten trigger windows pass. Camera and surface discrepancies still block full acceptance.</p>
<p>Open a study below and select an object and stage. The same model ID follows it through every attempt. Inspect measured evidence, contact edges, verification and the rollback reason.</p>
<p>Promotion means a relative improvement. The release decision also requires every mandatory observation, active collider, stability check and the strict replay score.</p>
<a href="press-159/index.html">Inspect the example</a> · <a href="trials.csv">Download all trials</a></article></section>
<h2>Repair of existing scenes</h2><p>These studies started from development registrations. Each row shows the selected configuration. The independent clock check reloads that same scene.</p>
<div class=wrap><table><thead><tr><th>Study</th><th>Interventions</th><th>Promoted</th><th>Events</th><th>CRF</th><th>Clock check</th><th>Environment</th></tr></thead><tbody>__SINGLES__</tbody></table></div>
<h2>Three recording calibration</h2><p>Three experts and a separate master start from nominal inputs. Each version freezes a common registration policy before the same seven evaluation recordings. These repeatedly studied recordings are development data.</p>
<div class=wrap><table><thead><tr><th>Controller</th><th>Model calls</th><th>Trials</th><th>Test events</th><th>Mean test CRF</th><th>Test scenes passed</th></tr></thead><tbody>__PANELS__</tbody></table></div>
<footer>Event counts use the defined physical and observational checks. Effort is a timing proxy for the real buttons. Unknowns are retained. The reports can be used offline.
<a href="V13-RESULTS.md">Study notes</a> · <a href="evidence.json">Evidence index</a> · <a href="V13.md">Operator guide</a></footer></main></html>"""


def selected(s):
    ids={tid for series in s["selected"].values() for tid in series}
    if s["panels"] and any(s["panels"].values()):
        return [r for r in s["rows"] if r["split"]=="test"]
    return [r for r in s["rows"] if r["id"] in ids]


def events(v):
    x=v["quality"]["counts"]["interaction"]
    return x.get("pass",0),sum(x.values())


def record(folder,output):
    info=load(folder/"summary.json")
    if sha(folder/"freeze.json")!=info["freeze"]:raise ValueError("Study freeze changed")
    if digest([r for r in info["rows"] if r["split"]!="test"])!=load(folder/"freeze.json")["calibration"]:
        raise ValueError("Training receipts changed")
    for r in info["rows"]:
        if load(folder/"reviews"/r["id"]/"verdict.json")!=r["verdict"]:raise ValueError("Changed verdict")
        if any(sha(folder/"receipts"/(r["run"]+"-"+op+".json"))!=receipt for op,receipt in r["simulation"].items()):
            raise ValueError("Changed solver receipt")
    save(folder,info,output)
    selections=folder/"selected"
    if selections.exists():copytree(selections,output/"selected",dirs_exist_ok=True)
    write(output/"worlds.json",info["models"])
    chosen=selected(info)
    total=sum(events(r["verdict"])[1] for r in chosen)
    count=sum(events(r["verdict"])[0] for r in chosen)
    tests=len(chosen)
    summary=dict(study=folder.name,version=info["version"],task=info["task"],freeze=info["freeze"],
                 score=sum(r["verdict"]["score"] for r in chosen)/tests,
                 accepted=sum(r["verdict"]["accepted"] for r in chosen),
                 trials=len(info["rows"]),decisions=len(info["decisions"]),calls=len(info["calls"]),
                 promotions=sum(d["promoted"] for d in info["decisions"]),events=count,total=total,
                 evaluated=[r["episode"] for r in chosen],report=sha(output/"index.html"),csv=sha(output/"checks.csv"))
    if len(chosen)==1:summary["numerical"]=chosen[0]["verdict"]["inspection"]["numerical"]
    return info,summary


def assemble(dest,listing,media):
    dest.mkdir(parents=True,exist_ok=True)
    singles=[];panels=[];studies=[]
    video=load(media.with_suffix(".json"))
    if sha(media)!=video["movie"]:raise ValueError("Movie mismatch")
    copyfile(media,dest/"comparison.mp4")
    copyfile(media.with_suffix(".jpg"),dest/"preview.jpg")
    copyfile(ROOT/"V13.md",dest/"V13.md")
    if (media.parent/"V13-RESULTS.md").exists():
        copyfile(media.parent/"V13-RESULTS.md",dest/"V13-RESULTS.md")
    else:
        copyfile(ROOT/"V13.md",dest/"V13-RESULTS.md")
    with (dest/"trials.csv").open("w",newline="") as stream:
        table=csv.writer(stream)
        table.writerow("study trial episode owner operator split selected accepted score events total numerical motion_sha256".split())
        for name,title,folder in listing:
            s,m=record(folder,dest/name)
            if name=="press-159" and (s["freeze"]!=video["freeze"] or selected(s)[0]["id"]!=video["trial"]):
                raise ValueError("Mismatched video selection")
            for r in s["rows"]:
                v=r["verdict"]
                table.writerow([name,r["id"],r["episode"],r["owner"],r["operator"],r["split"],
                       r in selected(s),v["accepted"],v["score"],*events(v),v["inspection"]["numerical"],r["command_sha256"]])
            link=f'<a href="{name}/index.html">{h(title)}</a>'
            hits=f'{m["events"]} / {m["total"]}'
            score=f'{m["score"]:.3f}'
            if len(m["evaluated"])==1:
                ok='<span class="ok">Accepted</span>' if m["accepted"] else '<span>Blocked</span>'
                singles.append(f'<tr><td>{link}</td><td>{m["decisions"]}</td><td>{m["promotions"]}</td><td>{hits}</td><td>{score}</td><td>{m["numerical"]}</td><td>{ok}</td></tr>')
            else:
                panels.append(f'<tr><td>{link}</td><td>{m["calls"]}</td><td>{m["trials"]}</td><td>{hits}</td><td>{score}</td><td>{m["accepted"]} / {len(m["evaluated"])}</td></tr>')
            studies.append(m)
    write(dest/"evidence.json",dict(video=video,studies=studies))
    (dest/"index.html").write_text(TEMPLATE.replace("__SINGLES__","".join(singles)).replace("__PANELS__","".join(panels)))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("listing",type=Path,help="JSON array of local folder name, title and study root triples")
    parser.add_argument("media",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    assemble(args.output,[(name,title,Path(src)) for name,title,src in load(args.listing)],args.media)
