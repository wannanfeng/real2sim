"""Development-only prefix solver. No full replay, scoring or selection here."""
import argparse
import sys
import time
import traceback
import importlib
from pathlib import Path

from experiments.io import ROOT, load, write


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu", type=int, default=1)
    p.add_argument("--dir", type=Path, default=ROOT / "outputs/rebuild11/hang/screen")
    args = p.parse_args()
    args.dir.mkdir(parents=True, exist_ok=True)
    sys.argv = sys.argv[:1]
    import torch
    from isaacsim import SimulationApp
    app = SimulationApp(dict(headless=True, active_gpu=args.gpu, physics_gpu=args.gpu,
                             multi_gpu=False, width=960, height=540,
                             renderer="RaytracedLighting", anti_aliasing=2,
                             extra_args=["--/app/hangDetector/timeout=1800", "--/app/asyncRendering=false"]))
    try:
        import carb
        carb.settings.get_settings().set_bool("/physics/updateToUsd", False)
        from v11 import hang
        hang._check(99)
        with hang._modules():
            import world
            write(args.dir / "ready.json", {"ready": True})
            expiry = time.monotonic() + 1800
            while time.monotonic() < expiry and not (args.dir / "stop").exists():
                pending = [a for a in sorted(args.dir.glob("job_*.json")) if not a.with_suffix("").exists()]
                if not pending:
                    time.sleep(.25)
                    continue
                path = pending[0]
                output = path.with_suffix("")
                output.mkdir()
                try:
                    from tools import fit_hang11_prefix
                    module = importlib.reload(fit_hang11_prefix)
                    t0 = time.monotonic()
                    print("Screening", path, flush=True)
                    result = module.prefix(world, load(path), output)
                    result["seconds"] = time.monotonic() - t0
                    write(output / "result.json", result)
                    print("Completed", path, result["seconds"], flush=True)
                except Exception:
                    traceback.print_exc()
                    (output / "error.txt").write_text(traceback.format_exc())
                expiry = time.monotonic() + 1800
    finally:
        app.close()


if __name__ == "__main__":
    main()
