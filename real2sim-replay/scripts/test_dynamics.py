"""Offline behavioral regressions. Run from the package with python scripts/test_dynamics.py."""
import json
import unittest
from pathlib import Path
from audit_dynamics import audit, read_frames

ROOT = Path(__file__).resolve().parents[1]


def evaluate(kind, real, sim, **options):
    check = dict(id="event", stage="release", object="part", event="impact",
                 metric=kind, unit="mm", source="synthetic", basis="test fixture",
                 role="required", window=[0, len(real)-1], ref="ref", sim="sim")
    check.update(options)
    frames = {i: dict(ref=str(x), sim=str(y)) for i, (x, y) in enumerate(zip(real, sim))}
    return audit(dict(runs=["trial"], fps=30, checks=[check]), frames)


def row(*args, **kwargs):
    return evaluate(*args, **kwargs)["rows"][0]


class DynamicsTests(unittest.TestCase):
    def test_archived_runs(self):
        path = ROOT/"assets/dynamics/task05_99.json"
        plan = json.loads(path.read_text(encoding="utf-8"))
        data = read_frames((path.parent/plan["data"]).read_bytes())
        result = audit(plan, data)
        rows = {(r["run"], r["id"]): r for r in result["rows"]}
        self.assertEqual([len(rows[r, "cup_swing"]["sim"]["peaks"]) for r in plan["runs"]], [1, 4, 4])
        self.assertEqual(rows["old", "cup_rest"]["status"], "pass")
        self.assertEqual(rows["old", "cup_settle"]["status"], "mismatch")
        self.assertEqual(rows["q16", "cup_settle"]["sim"]["settled_frame"], 688)
        self.assertEqual(rows["q16", "cup_swing"]["sim"]["periods"], [26, 29, 30])
        for run, failures in [("old", {"rack_yaw", "disk_center", "cup_swing", "cup_settle"}),
                              ("q16", {"disk_center"}), ("q20", {"disk_center", "pink_rest_u", "pink_rest_v"})]:
            self.assertEqual({k for r, k in rows if r == run and rows[r, k]["status"] != "pass"}, failures)

    def test_late_disturbance_and_incomplete_tail(self):
        opts = dict(band=.2, dwell=3, target=0, timing=1)
        x = [4, 2, 0, 0, 0, 0, 0, 0, 0]
        r = row("settle", x, [4, 2, 0, 0, 0, 3, 0, 0, 0], **opts)
        self.assertEqual(r["sim"]["settled_frame"], 6)
        self.assertEqual(r["status"], "mismatch")
        for a in [[0]*9, [3]*8+[0]]:
            self.assertEqual(row("settle", a, a, **opts)["status"], "unknown")

    def test_rebound_gap(self):
        opts = dict(contact_band=.2, timing=0, tol=.4)
        x = [6, 2, .1, 2, 4, 1, .1, 0]
        r = row("rebound", x, x, **opts)
        self.assertEqual(r["status"], "pass")
        self.assertEqual(r["ref"], dict(impact=2, height=4, peak=4, recontact=6))
        for y in [[6, 2, 0, 0, 0, 0, 0, 0], [6, 2, .1, 1, 6, 1, 0, 0],
                  [6, 2, 0, 4, 3, 1, 0, 0], [6]*8]:
            self.assertEqual(row("rebound", x, y, **opts)["status"], "mismatch")
        self.assertEqual(row("rebound", x[:-2], x[:-2], **opts)["status"], "unknown")
        y = [3, 2, 0, .1, 0]
        self.assertEqual(row("rebound", y, y, **opts)["status"], "pass")

    def test_missing_and_bad_indices(self):
        for gap in ["", "NaN", "inf"]:
            self.assertEqual(row("residual", [0, gap, 0], [0]*3, limit=1)["status"], "unknown")
        self.assertEqual(row("residual", [0]*3, [0]*2, limit=1)["status"], "unknown")
        for raw in [b"frame,a\n10,3\n10,4\n", b"frame,a\n1.5,0", b"frame,a,a\n0,0,0"]:
            with self.assertRaises(ValueError):
                read_frames(raw)

    def test_turn_unwrap_and_sign(self):
        x = [179, 179, -179, -176, -178, 179]
        opts = dict(unit="deg", direction=1, onset=1, before=1, after=5,
                    extreme=[2, 4], timing=0, tol=1)
        r = row("turn", x, [179, 179, 181, 184, 182, 179], **opts)
        self.assertAlmostEqual(r["ref"]["turn"], 5)
        self.assertEqual(r["status"], "pass")
        self.assertEqual(row("turn", x, [179, 179, 177, 174, 177, 179], **opts)["status"], "mismatch")

    def test_translation_catches_direction_and_return(self):
        c = dict(id="t", metric="translation", stage="test", event="push", object="part",
                 unit="mm", role="required", basis="test", source="synthetic", window=[0, 2],
                 ref=["u","v"], sim=["x","y"], before=0, after=2, tol=1, excursion_tol=1)
        for sim in [[0, -2, -2], [0, 8, 2]]:
            frames = {i: dict(u=str(u), v="0", x=str(x), y="0")
                      for i, (u,x) in enumerate(zip([0,2,2], sim))}
            result = audit(dict(runs=["trial"], fps=30, checks=[c]), frames)
            self.assertEqual(result["summary"]["trial"]["verdict"], "mismatch")

    def test_decay_is_independently_checkable(self):
        x = [0, 5, 0, -5, 0, 2, 0, -2, 0]
        y = [0, 5, 0, -5, 0, 5, 0, -5, 0]
        opts = dict(distance=2, prominence=1, cycles=2, max_peaks=2, direction=1,
                    period=[3,5], timing=0, tol=9, rel_tol=0, decay_tol=.1)
        self.assertEqual(row("swing", x, y, **opts)["status"], "mismatch")
        self.assertEqual(row("swing", x, x, **opts)["status"], "pass")
        self.assertEqual(row("swing", [0]*9, y, **opts)["status"], "unknown")

    def test_diagnostic_only_is_not_a_pass(self):
        r = evaluate("residual", [0, 0], [0, 0], role="diagnostic", limit=.1)
        self.assertEqual(r["summary"]["trial"]["verdict"], "unknown")


if __name__ == "__main__":
    unittest.main()

