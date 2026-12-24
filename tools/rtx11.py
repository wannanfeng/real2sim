"""Start one read-only RTX job from an exported solved stage. Use the Isaac Python environment."""
from pathlib import Path
import json,sys,os,time,runpy

def main(box,gpu):
    sys.argv=sys.argv[:1]
    import torch
    from isaacsim import SimulationApp
    app=SimulationApp(dict(headless=True,active_gpu=gpu,physics_gpu=gpu,multi_gpu=False,
        width=1280,height=720,renderer="RaytracedLighting",anti_aliasing=2,
        extra_args=["--/app/hangDetector/timeout=1800","--/app/asyncRendering=false"]))
    try:
        (box/'ready').touch()
        deadline=time.monotonic()+3600
        while not (box/'job.json').exists():
            if (box/'stop').exists() or time.monotonic()>deadline:return
            time.sleep(.5)
        job=json.loads((box/'job.json').read_text())
        capture=runpy.run_path(str(Path(__file__).with_name("film11.py")))["capture"]
        capture(app,job)
        (box/'done').touch()
    finally:app.close()
if __name__=="__main__":
    main(Path(sys.argv[1]).resolve(),int(sys.argv[2]))
