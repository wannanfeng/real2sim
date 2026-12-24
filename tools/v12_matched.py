"""Bind historical renders only after a full array match with the new solves."""
import argparse
from pathlib import Path
import subprocess
import sys

import numpy as np

from experiments.io import ROOT,load,write,sha
from v12.review import bind_movie,entry,render
from v12.driver import check,VERSION


def compare(old,live,name):
    a=old/name
    b=live/name
    with np.load(a,allow_pickle=False) as x,np.load(b,allow_pickle=False) as y:
        check(set(x.files)==set(y.files),"Missing trace "+name)
        for key in x.files:
            check(x[key].dtype==y[key].dtype and np.array_equal(x[key],y[key]),"Trace mismatch "+name+"/"+key)
        return dict(fields=x.files,archived=sha(a),live=sha(b))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archived",type=Path,required=True,help="Directory of original taskNN-EP v11 study roots")
    p.add_argument("--video-dir",type=Path,required=True)
    p.add_argument("--new",type=Path,nargs="+",required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    out=args.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    cards=[];receipts=[]
    for root in args.new:
        root=root.resolve()
        plan=load(root/"protocol.json")
        check(plan["version"]==VERSION and len(plan.get("fixed_episodes",[]))==1,"Expected single fixed v12 trial")
        task=plan["task"]
        ep,=plan["fixed_episodes"]
        name=f"task{task:02d}-{ep}"
        original=(args.archived/name).resolve()
        for folder in (original,root):
            subprocess.run([sys.executable,"-B","pipeline.py","study","audit","--out",str(folder)],
                           cwd=ROOT,check=True)
        old=load(original/"summary.json")
        new=load(root/"summary.json")
        a,=old["rows"]
        b,=new["rows"]
        check(a["id"]==b["id"] and a["command_sha256"]==b["command_sha256"],"Different replay clocks")
        prior=original/"runs"/a["id"]
        run=root/"runs"/b["id"]
        source_data={k:compare(prior,run,k) for k in ("states.npz","substeps.npz","robot.npz")}
        movie=bind_movie(args.video_dir,original,plan,old,a,out)
        review=load(run/"quality.json")
        cards.append(dict(entry(b,review,movie,True),matched=True))
        compact=out/name
        for path in [run/"quality.json",run/"verdict.json",run/"crf.json",root/"tracks"/f"{ep}.json",
                     root/"preflight"/(b["id"]+".json"),run/"environment.json"]:
            dest=compact/("preflight.json" if path.parent.name=="preflight" else "tracks.json" if path.parent.name=="tracks" else path.name)
            write(dest,load(path))
        receipts.append(dict(task=task,episode=ep,arrays=source_data,media_sha256=sha(out/movie),
                 original_freeze=old["freeze"],new_freeze=new["freeze"],quality_sha256=sha(compact/"quality.json"),
                 recorded_score=a["verdict"]["score"],score=b["verdict"]["score"],accepted=b["verdict"]["accepted"]))
    render(out,cards)
    write(out/"matches.json",dict(trials=receipts,viewer_sha256=sha(out/"index.html"),csv_sha256=sha(out/"checks.csv")))
    print("MATCHED",len(cards),out)


if __name__=="__main__":main()
