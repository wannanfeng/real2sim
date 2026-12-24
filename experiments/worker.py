"""Trusted Isaac process. Only the verifier launches this file, never candidate code."""
import os
from pathlib import Path
import sys
import time
import traceback
from .candidate import apply
from .extract import path_setup, extract
from .io import ROOT, EXAMPLES, load, write, sha
from .runner import CASES

def solve_batch(request):
    from pxr import Usd
    import carb
    carb.settings.get_settings().set_bool("/physics/updateToUsd", False)
    path_setup()
    case = request["case"]
    scripts, outputs = CASES[case]
    if case == "17-170":
        from replay import solve
    else:
        from simulate20 import solve
    source = ROOT/"scripts"/scripts
    obs = ROOT/"outputs"/outputs/"work/obs.npz"
    spec = load(EXAMPLES/case/"reference.json")
    for job in request["jobs"]:
        start = time.monotonic()
        folder = Path(job["folder"])
        try:
            if sha(obs) != job["obs_sha256"]:
                raise ValueError("Robot input changed")
            settings = load(source/"world.json")
            layout = load(source/"layout.json")
            apply(case, job["candidate"], settings, layout)
            mode = job["control"]
            kwargs = {"extend": False} if case == "17-170" else {}
            solve(folder, mode=mode, params=settings, layout=layout, **kwargs)
            x = extract(folder, spec, obs)
            x["diagnostics"]["solve_and_extract_s"] = time.monotonic()-start
            write(folder/"observation.json", x)
            print("MEASURED", folder.name, flush=True)
        except Exception as e:
            traceback.print_exc()
            write(folder/"error.json", {"error": str(e)[:500]})
    print("BATCH_COMPLETE", case, Usd.GetVersion(), flush=True)


def main():
    request = load(sys.argv[1])
    sys.argv = sys.argv[:1]
    os.environ.pop("PRESS_DIR", None)
    import torch
    from isaacsim import SimulationApp
    gpu = request["gpu"]
    app = SimulationApp(dict(headless=True, active_gpu=gpu, physics_gpu=gpu,
        multi_gpu=False, width=960, height=540, renderer="RaytracedLighting",
        anti_aliasing=2, extra_args=["--/app/hangDetector/timeout=1800", "--/app/asyncRendering=false"]))
    try:
        solve_batch(request)
    finally:
        app.close()


if __name__ == "__main__":
    main()
