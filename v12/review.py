"""Read-only regression of archived full trials, plus the shared viewer."""
import argparse
import csv
import json
from pathlib import Path
import shutil
import os

from experiments.io import load, plain, write, sha, digest, ROOT
from v11.worker import adapter
from v11 import environment, priors
from . import quality, video
from .driver import VERSION, pins, check


def entry(row, report, movie=None, historical=False):
    v=row["verdict"]
    return dict(id=row["id"],task=report["task"],episode=report["episode"],split=row["split"],
                score=v["score"],accepted=v["accepted"],strict=v["strict_verified"],
                crf_only_accepted=v["crf_only_accepted"],summary=report["summary"],
                gates=report["gates"],movie=movie,historical=historical)


def render(target, items):
    target.mkdir(parents=True, exist_ok=True)
    template=Path(__file__).with_name("viewer.html").read_text()
    js=json.dumps(items,separators=(",",":"),ensure_ascii=True,allow_nan=False).replace("<","\\u003c")
    (target/"index.html").write_text(template.replace("/*REVIEWS*/",js))
    with (target/"checks.csv").open("w",newline="") as stream:
        writer=csv.writer(stream)
        writer.writerow("trial task episode split section object stage role start end anchor status reason source metrics_json".split())
        for trial in items:
            for k,group in trial["gates"].items():
                for r in group["rows"]:
                    writer.writerow([*[trial[c] for c in ("id","task","episode","split")],k,
                         *[r.get(c,"") for c in ("object","stage","role","start","end","frame","status","reason","source")],
                         json.dumps(r["metrics"],separators=(",",":"),allow_nan=False)])


def save(root,summary):
    from tools.v11_report import save as crf
    crf(root,summary)
    short=root/"report"
    (short/"index.html").replace(short/"crf.html")
    items=[]
    for row in summary["rows"]:
        if row["verdict"].get("error"):continue
        path=root/"runs"/row["id"]/"quality.json"
        check(sha(path)==row["quality_sha256"],"Review receipt changed")
        items.append(entry(row,load(path)))
    render(short,items)


def preflight(a):
    case=adapter(a.task).case(a.episode)
    if a.environment:
        env=load(a.environment)
    else:
        env=dict(layout=environment.baseline(a.task,a.episode),table_mm=0.,model=priors.default(case),
                 evidence="Nominal F0 registration, before calibration or replay.")
    data=quality.before(a.task,a.episode,env)
    write(a.out,data)
    for key in ("initial","inventory"):
        print(key,data[key]["status"])
        for r in data[key]["rows"]:
            m=r["metrics"]
            print(r["object"],r["status"],"overhead_px",m.get("overhead_px"),"wrist_px",m.get("wrist_px"),r["reason"])
    print("Preflight",a.out)
    return 2 if a.require_pass and data["mode"]!="candidate" else 0


def bind_movie(media,root,plan,summary,trial,target):
    matches=[m for m in load(media/"trace-bindings.json") if
             m["task"]==plan["task"] and m["episode"]==trial["episode"] and m["freeze"]==summary["freeze"]]
    if len(matches)!=1:raise ValueError("No unique matching movie")
    row=matches[0]
    video_name=row["video"]
    if Path(video_name).name!=video_name:raise ValueError("Invalid movie name")
    check(row["same_solver_arrays"] and row["video_sha256"]==sha(media/video_name)
          and row["verified_frames"]==trial["verdict"]["strict"]["frames"] and
          row["playback_sha256"]==sha(root/"runs"/trial["id"]/"replay.usdc"),"Movie and playback do not match")
    dest=target/"media"/video_name
    dest.parent.mkdir(exist_ok=True)
    if dest.exists():raise FileExistsError(dest)
    shutil.copyfile(media/video_name,dest)
    return "media/"+video_name


def regrade(a):
    from v11.cli import verify as old
    target=a.out.resolve()
    if target.exists() and any(target.iterdir()):raise ValueError("Use an empty review destination")
    target.mkdir(parents=True,exist_ok=True)
    runs=[]; receipts=[]
    code=pins()
    for root in a.source:
        root=root.resolve()
        check(not target.is_relative_to(root),"Keep derived reviews outside the archived study")
        plan=load(root/"protocol.json")
        check(plan.get("version")=="EvidenceReplay-11","Regrade needs a full v11 study. Audit new runs in place.")
        summary=old(root,deep=a.deep)
        t=plan["task"]
        for trial in summary["rows"]:
            if trial["verdict"].get("error"):raise ValueError("Missing solved record "+trial["id"])
            ep=trial["episode"]
            run=root/"runs"/trial["id"]
            folder=target/f"{t:02d}-{ep}"/trial["id"]
            case=adapter(t).case(ep)
            env=load(run/"environment.json")
            pre=quality.before(t,ep,env)
            real=video.collect(t,ep,case,load(root/"evidence"/f"{ep}.json"))
            report=quality.inspect(t,ep,env,run,case,real,pre)
            fresh=dict(trial,verdict=quality.apply(trial["verdict"],report["summary"]))
            movie=bind_movie(a.video_dir,root,plan,summary,trial,target) if a.video_dir else None
            row=entry(fresh,report,movie,True)
            runs.append(row)
            for key,obj in (("tracks",real),("preflight",pre),("quality",report),("verdict",fresh["verdict"])):
                write(folder/(key+".json"),obj)
            receipts.append(dict(task=t,episode=ep,trial=trial["id"],historical_freeze=summary["freeze"],
                 historical_verdict=sha(run/"verdict.json"),preflight=digest(pre),review=digest(report),
                 verdict=digest(fresh["verdict"]),source_video=real["sha256"],movie=sha(target/movie) if movie else None))
            print("REGRADED",t,ep,trial["id"],row["score"],"accepted",row["accepted"],
                  row["summary"]["counts"],flush=True)
    if not runs:raise ValueError("No complete traces")
    check(code==pins(),"Inspection code changed during regression")
    render(target,runs)
    write(target/"review.json",dict(version=VERSION,code=code,records=receipts,
          index_sha256=sha(target/"index.html"),checks_sha256=sha(target/"checks.csv"),
          note="Retrospective review only. No held-out results or edits to historical verdicts."))
    print("Report",target/"index.html")
    return 2 if a.require_pass and any(not row["accepted"] for row in runs) else 0


def utility(argv):
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument("action",choices=("preflight","regrade"))
    if argv[0]=="preflight":
        p.add_argument("--task",required=True,type=int,choices=[5,17,39])
        p.add_argument("--episode",required=True,type=int)
        p.add_argument("--environment",type=Path,help="Static reset JSON. Omit for nominal F0.")
    else:
        p.add_argument("--source",type=Path,nargs="+",required=True,help="Original full v11 study directories")
        p.add_argument("--video-dir",type=Path,help="Optional review movies with trace-bindings.json")
        p.add_argument("--deep",action="store_true",help="Re-extract the archived solver measurements too")
    p.add_argument("--out",type=Path,required=True,help="Preflight JSON file or fresh review directory")
    p.add_argument("--require-pass",action="store_true")
    args=p.parse_args(argv)
    return (preflight if args.action=="preflight" else regrade)(args)
