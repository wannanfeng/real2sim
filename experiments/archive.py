"""Rebuild small numerical fixtures from local, trusted full physics runs."""
import argparse
from pathlib import Path
from . import protocols
from .extract import extract
from .io import load, write

LABELS = ("raw", "measured", "adapted", "stiffer", "skip")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--press", type=Path)
    parser.add_argument("--wire", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not (args.press or args.wire):
        parser.error("Specify --press or --wire")
    for case, root, names in [
        ("17-170", args.press, ("direct", "measured", "final", "stiff", "skip")),
        ("20-238", args.wire, ("raw", "state", "final", "stiff", "skip")),
    ]:
        if root is None:
            continue
        spec = (protocols.press(load(root/"alignment.json")["measured_press_windows"])
                if case == "17-170" else protocols.wire(load(root/"real.json")))
        write(args.out/case/"reference.json", spec)
        for name, label in zip(names, LABELS):
            result = extract(root/name, spec, root/"work/obs.npz")
            write(args.out/case/(label+".json"), result)
            print("Extracted", case, label, flush=True)


if __name__ == "__main__":
    main()
