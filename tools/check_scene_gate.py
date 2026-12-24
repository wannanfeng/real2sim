"""Offline USD fault injection. Requires pxr, NumPy and a trusted Task 17 construction."""
import argparse
import json
from pathlib import Path
import shutil
import sys
import tempfile

from pxr import Usd, UsdPhysics
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.io import EXAMPLES, load, plain, sha
from experiments.metric import score
from experiments.scene import audit


def test(path):
    original = sha(path)
    ref = load(EXAMPLES/"17-170/reference.json")
    data = load(EXAMPLES/"17-170/adapted.json")
    results = []
    with tempfile.TemporaryDirectory() as tmp:
        for label in ("unchanged", "disabled_pad", "kinematic_base", "short_slider"):
            # Copies are deliberately inconsistent with the fixed trace. No new dynamics claim.
            altered = Path(tmp)/(label+".usdc")
            shutil.copyfile(path, altered)
            stage = Usd.Stage.Open(str(altered))
            root = "/World/E000/"
            if label == "disabled_pad":
                pad = stage.GetPrimAtPath(root+"D06")
                shape = next(p for p in pad.GetChildren() if p.HasAPI(UsdPhysics.CollisionAPI))
                UsdPhysics.CollisionAPI(shape).GetCollisionEnabledAttr().Set(False)
            elif label == "kinematic_base":
                UsdPhysics.RigidBodyAPI(stage.GetPrimAtPath(root+"D00")).GetKinematicEnabledAttr().Set(True)
            elif label == "short_slider":
                UsdPhysics.PrismaticJoint.Get(stage, root+"Slider0").GetLowerLimitAttr().Set(-.002)
            stage.GetRootLayer().Save()
            x = load(EXAMPLES/"17-170/adapted.json")
            x["values"].update(plain(audit(altered, "17-170")))
            y = score(ref, x)
            if y["accepted"] != (label == "unchanged"):
                raise RuntimeError(f"Wrong gate decision for {label}")
            results.append(dict(fault=label, score=y["score"], accepted=y["accepted"],
                                invalid=y["invalid"], failed=y["failed"]))
    if sha(path) != original:
        raise RuntimeError("Source USD changed")
    return dict(kind="Structural fault injection with fixed replay evidence", source_sha256=original,
                command_sha256=data["diagnostics"]["command_sha256"], results=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("construction", type=Path)
    args = parser.parse_args()
    print(json.dumps(test(args.construction.resolve()), indent=2))
