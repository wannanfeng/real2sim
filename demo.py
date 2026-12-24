"""Recompute the press checks on a small, frozen PhysX trace without a GPU."""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from experiments.io import ROOT, load, sha
from v11 import press, strict
from v12 import interaction

DEMO = ROOT / "examples/v16/press-159"


def check_bundle(folder=DEMO):
    expected = load(folder / "checksums.json")
    for name in ("configuration.json", "states.npz", "substeps.npz", "switches.json",
                 "quality.json", "verdict.json"):
        if sha(folder / name) != expected[name]:
            raise ValueError(f"Demo input changed or incomplete: {name}")

    scene = load(folder / "configuration.json")
    if (scene["task"], scene["episode"]) != (17, 159):
        raise ValueError("Wrong reference recording")
    case = press.case(159)
    q = strict.source(case["obs"])
    if not scene["trajectory"] == strict.signature(q[1:]):
        raise ValueError("Wrong recorded motion")
    with np.load(folder / "states.npz", allow_pickle=False) as s:
        strict.check_commands(q, s["q"][0], s["commands"])
        if not np.array_equal(s["q"], q):
            raise ValueError("Measured follower state mismatch")

    result = interaction.evaluate(17, 159, scene["config"]["environment"], folder)
    quality = load(folder / "quality.json")["gates"]
    saved = quality["interaction"]["rows"]
    rows = result["rows"]
    if not rows or len(rows) != len(saved):
        raise ValueError(result.get("reason", "Missing press events"))
    events = []
    for row, reference in zip(rows, saved, strict=True):
        if row["status"] != "pass" or row["stage"] != reference["stage"] or row["status"] != reference["status"]:
            raise ValueError(f"Press verification failed for {row['stage']}: {row['reason']}")
        measurements = row["metrics"]
        fields = ("peak_effort_frame", "first_contact_frame", "peak_travel_mm",
                  "trigger_frames", "release_frames", "contact_ms")
        for key in fields:
            if not np.allclose(measurements[key], reference["metrics"][key], atol=1e-6, rtol=0):
                raise ValueError(f"Unexpected {key} at {row['stage']}")
        events.append(dict(stage=row["stage"], hand=row["arm"], button=row["object"],
                           **{key: measurements[key] for key in fields}))

    verdict = load(folder / "verdict.json")
    tracking = Counter(r["status"] for r in quality["tracking"]["rows"])
    return dict(task=17, episode=159, source="Recorded follower and saved PhysX states",
                frames=len(q), channels=q.shape[1], physics_hz=result["hz"],
                measured_motion_verified=True, events=events,
                saved_scene=dict(crf=verdict["score"], accepted=verdict["accepted"],
                                 tracking=dict(tracking), failed=verdict["failed"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="Print machine-readable results")
    args = parser.parse_args()
    result = check_bundle()
    if args.json:
        print(json.dumps(result, allow_nan=False, indent=2))
        return
    print("Task 17 / Episode 159    Recorded press trace    CPU verification")
    print(f"Motion verified   {result['frames']} frames x {result['channels']} channels at 30 Hz")
    print(f"Saved PhysX contact samples at {result['physics_hz']} Hz")
    print("\nEvent       Hand    Button      Contact frame  Trigger frame  Travel (mm)")
    for item in result["events"]:
        print(f"{item['stage']:11} {item['hand']:7} {item['button']:10}"
              f"{item['first_contact_frame']:13.3f} {item['trigger_frames'][0]:14.3f}"
              f"{item['peak_travel_mm']:13.3f}")
    print(f"\nVerified {len(result['events'])} press windows from the saved contacts and cap motion.")
    scene = result["saved_scene"]
    print(f"Archived scene   CRF {scene['crf']:.3f}   Accepted {scene['accepted']}"
          f"   Unresolved tracking windows {scene['tracking'].get('unknown', 0)}")
    print("Open examples/v16/arm-contact.html in a browser and select Task 17 / #159.")
    print("For a new Isaac simulation use the live replay instructions in README.md.")


if __name__ == "__main__":
    main()
