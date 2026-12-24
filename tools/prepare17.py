"""Prepare Task 17 from separately obtained, hash-pinned dependencies. No downloads."""
from pathlib import Path
import argparse
import hashlib
import json
import shutil

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "press17"
WHEEL = "se3labs-0.0.4-py3-none-any.whl"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--i2rt", type=Path, required=True, help="root of the I2RT Git checkout with LICENSE and i2rt/")
    p.add_argument("--sdk-wheel", type=Path, required=True, help="path to your local SE3 Labs wheel, version 0.0.4")
    p.add_argument("--with-wire", action="store_true", help="Also stage the Task 20 runner input")
    p.add_argument("--with-cover", action="store_true", help="Stage Task 13 solver input and sparse anchors")
    a = p.parse_args()
    pins = json.loads((EXAMPLE / "sources.json").read_text())
    assets = ROOT / "assets"
    dest = ROOT / "outputs/press17_170"
    pairs = [(a.sdk_wheel, assets / "se3labs/0.0.4" / WHEEL, pins["wheel_sha256"])]
    for name, sha in pins["model"].items():
        pairs.append((a.i2rt / name, assets / "i2rt" / name, sha))
    for name, sha in pins["example"].items():
        folder = {"obs.npz": "work", "episode.json": "work", "alignment.json": "",
                  "states.npz": "final", "substeps.npz": "final"}[name]
        pairs.append((EXAMPLE / name, dest / folder / name, sha))
    if a.with_cover:
        src13=ROOT/"examples/experiment/13-130"
        dest13=ROOT/"outputs/cover13_130"
        reference=src13/"reference.json"
        pairs.extend([(src13/"obs.npz",dest13/"work/obs.npz",json.loads(reference.read_text())["obs_sha256"]),
                      (reference,dest13/"real.json",digest(reference))])
    if a.with_wire:
        extra = ROOT/"examples/experiment"
        digest20 = json.loads((extra/"asset_pins.json").read_text())["portable_wire_obs_sha256"]
        pairs.append((extra/"wire20.npz", ROOT/"outputs/wire20b_238/work/obs.npz", digest20))
    for source, target, expected in pairs:
        if not source.is_file() or digest(source) != expected:
            p.error(f"Missing or mismatched input {source}. See examples/press17/sources.json")
        if not target.resolve().is_relative_to(ROOT):
            p.error(f"Refusing path outside the working copy {target}")
        if target.exists() and digest(target) != expected:
            p.error(f"Existing file differs. Use a fresh checkout. {target}")
    for source, target, expected in pairs:
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            with source.open("rb") as src, target.open("xb") as dst:
                shutil.copyfileobj(src, dst)
        if digest(target) != expected:
            raise RuntimeError(f"Validation failed {target}")
    print("Task 17 #170 ready for loop --no-render, verified", len(pairs), "files")


if __name__ == "__main__":
    main()

