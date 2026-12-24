"""Compare baseline, rejected interventions and selected calibration scenes across studies."""
import argparse
from collections import Counter
import csv
from html import escape
import json
from pathlib import Path
from experiments.io import load,sha
from v14.feedback import classify

def read(folder):
    summary=load(folder/'summary.json')
    freeze=load(folder/'freeze.json')
    if (sha(folder/'freeze.json')!=summary['freeze'] or freeze['protocol']!=sha(folder/'protocol.json')
            or freeze['selected']!=summary['selected']):
        raise ValueError('Changed freeze')
    rows=[]
    for row in summary['rows']:
        if row['split']!='calibration':continue
        identifier=row['id']
        if identifier!=Path(identifier).name:raise ValueError('Invalid receipt')
        target=folder/'reviews'/identifier
        for name,h in row['proofs'].items():
            if Path(name).name!=name or sha(target/name)!=h:raise ValueError('Changed review input')
        v=load(target/'verdict.json')
        if v!=row['verdict']:raise ValueError('Unbound verdict')
        q=load(target/'quality.json')
        g=load(target/'graph.json')
        issues=classify(q,g,v)
        report=q['summary']
        stats=report['counts']
        events=stats['interaction']
        path=folder/'decisions'/(identifier+'.json')
        decision=load(path) if path.exists() else {}
        rows.append(dict(study=folder.name,version=summary['version'],task=summary['task'],episode=row['episode'],trial=identifier,
            owner=row['owner'],operator=row['operator'],selected=identifier in summary['selected'][row['owner']],
            baseline=row['operator']=='baseline',crf=v['score'],verified_motion=v['strict_verified'],accepted=v['accepted'],
            events_pass=events.get('pass',0),events_total=sum(events.values()),pose=report['sections']['initial'],
            collision=report['sections']['collision'],numerical=v['inspection']['numerical'],
            tracking_pass=stats['tracking'].get('pass',0),tracking_unknown=stats['tracking'].get('unknown',0),
            tracking_fail=stats['tracking'].get('fail',0),regressions=len(decision.get('regressions',[])),
            issues=issues['counts'],freeze=summary['freeze']))
    return rows

def write(folders,out):
    rows=[r for d in folders for r in read(d)]
    out.mkdir(exist_ok=True,parents=True)
    (out/'trials.json').write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n')
    with (out/'trials.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:writer.writerow(dict(row,issues=json.dumps(row['issues'],sort_keys=True)))
    style="""body{background:#f4f5f1;color:#152e30;font:16px system-ui;margin:5% auto;width:min(1100px,94%)}
    h1{font-size:clamp(28px,5vw,51px);letter-spacing:-1.5px;line-height:1.07;margin:12px 0}
    p{line-height:1.55;max-width:80ch}small{color:#506466;letter-spacing:1px}
    section{background:white;border:1px solid #d4dcd9;border-radius:14px;padding:20px;margin:15px 0;overflow:auto}
    td,th{text-align:left;padding:10px 12px;border-bottom:1px solid #dce6e3;white-space:nowrap;font-size:14px}
    th{color:#496566;font-size:12px;text-transform:uppercase}table{width:100%;border-collapse:collapse}
    .selected{background:#e5f5f0}summary{cursor:pointer;font-weight:630}h2{margin:0 0 8px}
    b{color:#855204}a{color:#146d60}details{margin-top:12px}"""
    lines=['<!doctype html><html lang="en"><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1">',
        '<title>Single-owner calibration regressions</title><style>'+style+'</style><body>',
        '<small>REAL2SIM &nbsp; / &nbsp; DEVELOPMENT REGRESSIONS</small><h1>Which changes survived replay?</h1>',
        '<p>Only calibration runs appear here. The highlighted row is the retained scene. Trigger and grasp checks describe the simulated response to measured robot motion. CRF is on a 0–1 scale. Full acceptance also requires complete object observations and numerical checks.</p>']
    for d in folders:
        selected=[r for r in rows if r['study']==d.name]
        if not selected:continue
        r=selected[0]
        lines.append(f'<section><small>{escape(r["version"])} &nbsp; / &nbsp; {escape(d.name)}</small><h2>Task {r["task"]:02} · Episode {r["episode"]}</h2>')
        lines.append('<table><tr><th>Experiment</th><th>Events</th><th>CRF</th><th>F0 pose</th><th>Collision</th><th>Solver</th><th>Full verdict</th></tr>')
        for row in selected:
            vals=[row['operator'].replace('_',' '),f"{row['events_pass']} / {row['events_total']}",f"{row['crf']:.4f}",
                  row['pose'],row['collision'],row['numerical'],'accepted' if row['accepted'] else 'provisional']
            lines.append(('<tr class="selected">' if row['selected'] else '<tr>')+''.join('<td>'+escape(x)+'</td>' for x in vals)+'</tr>')
        lines.append('</table>')
        for row in selected:
            if not row['selected']:continue
            lines.append(f'<p>Object windows &nbsp; {row["tracking_pass"]} passed · {row["tracking_fail"]} failed · <b>{row["tracking_unknown"]} unknown</b></p>')
        lines.append('<details><summary>Failure categories and rollback evidence</summary>')
        for v in selected:
            info=' · '.join(k.replace('_',' ')+' '+str(n) for k,n in v['issues'].items()) or 'No remaining issues'
            lines.append(f'<p><strong>{escape(v["trial"])}</strong> &nbsp; {v["regressions"]} protected regressions<br>{escape(info)}</p>')
        lines.append('</details></section>')
    lines.append('<p>Numerical stability does not validate mass or friction. Unknown visual intervals remain unresolved. These cases were used for development and cannot establish held-out transfer.</p></body></html>')
    (out/'index.html').write_text('\n'.join(lines))
    return rows

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('studies',nargs='+',type=Path)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    write(a.studies,a.out)
