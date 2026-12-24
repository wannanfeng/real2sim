"""Render frame-matched watch trial views in Isaac. Accepts full Task 39 scene logs."""
from pathlib import Path
import argparse
import sys
import shutil

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--gpu",type=int,default=0)
    p.add_argument("--view",choices=["wrist","wide","profile"])
    p.add_argument("--start",type=int,default=840)
    p.add_argument("--end",type=int,default=1351)
    a=p.parse_args()
    folder=a.out.resolve()
    a.run=a.run.resolve()
    sys.argv=sys.argv[:1]
    import torch
    from isaacsim import SimulationApp
    app=SimulationApp(dict(headless=True,active_gpu=a.gpu,physics_gpu=a.gpu,multi_gpu=False,
        width=1280,height=720,renderer="RaytracedLighting",anti_aliasing=2,
        extra_args=["--/app/hangDetector/timeout=1800","--/app/asyncRendering=false"]))
    try:
        core=ROOT/"scripts/flex39c"
        if not core.exists():
            core=ROOT/"projects/39/sim/core"
        sys.path[:0]=[str(core),str(ROOT/"scripts/real2sim")]
        from export39 import export
        from render39 import capture
        folder.mkdir(exist_ok=False,parents=True)
        for f in ("states.npz","recipe.json"):
            shutil.copyfile(a.run/f,folder/f)
        export(folder)
        for view in ([a.view] if a.view else ["wrist","wide","profile"]):
            capture(app,folder,view,a.start,a.end)
        print("WATCH_VIEWS_COMPLETE",folder,flush=True)
    finally:
        app.close()


if __name__=="__main__":
    main()
