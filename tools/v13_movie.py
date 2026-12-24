"""Render the selected uninterrupted v13 trial, including visible arms, with the Isaac interpreter."""
import argparse
from pathlib import Path
import json,sys,time
from experiments.io import load,sha,write


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--id")
    parser.add_argument("--gpu",type=int,default=1)
    args=parser.parse_args()
    root=args.study.resolve()
    out=args.output.resolve()
    out.mkdir(parents=True,exist_ok=True)
    sys.argv=sys.argv[:1]
    import torch
    from isaacsim import SimulationApp
    app=SimulationApp(dict(headless=True,active_gpu=args.gpu,physics_gpu=args.gpu,multi_gpu=False,
            width=1280,height=720,renderer="RaytracedLighting",anti_aliasing=2,
            extra_args=["--/app/hangDetector/timeout=1800","--/app/asyncRendering=false"]))
    try:
        from v11.worker import adapter
        from v11 import environment
        from tools.film11 import capture
        for _ in range(150):
            if (root/"summary.json").exists():break
            time.sleep(2)
        summary=load(root/"summary.json")
        if summary["freeze"]!=sha(root/"freeze.json"):raise ValueError("Study changed")
        chosen=args.id or next(iter(summary["selected"].values()))[0]
        trial=next(x for x in summary["rows"] if x["id"]==chosen)
        run=root/"runs"/trial["run"]
        task,ep=summary["task"],trial["episode"]
        receipt=root/"receipts"/(trial["run"]+"-solve.json")
        if (not trial["verdict"]["strict_verified"] or sha(receipt)!=trial["simulation"]["solve"] or
            any(sha(run/f)!=h for f,h in load(receipt)["response"]["traces"].items())):
            raise ValueError("Unverified physical trajectory")
        staging=out/"source"
        staging.mkdir(exist_ok=False)
        for name in load(receipt)["response"]["traces"]:
            (staging/name).symlink_to(run/name)
        write(staging/"verdict.json",trial["verdict"])
        adapter(task).export_visual(ep,staging)
        environment.export_table(staging,task)
        job=dict(task=task,episode=ep,run=str(staging),out=str(out),step=1,views=["top","wide","profile","wrist"],
                 sha256=sha(staging/"replay.usdc"),freeze=summary["freeze"],trial=chosen)
        write(out/"job.json",job)
        capture(app,job)
        (out/"done").touch()
    finally:app.close()


if __name__=="__main__":main()
