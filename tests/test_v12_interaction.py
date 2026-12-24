"""Interaction controls use synthetic traces and optional archived replays."""
import unittest
import tempfile
from itertools import product
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from experiments.io import ROOT, load
from v12.interaction import Pinch, evaluate, inside_bin, switches
from v12.interaction_sources import Trace, Contacts, clearance


def sample():
    n = 31
    p = np.zeros((8*(n-1)+1, 5, 7))
    p[:, :, 6] = 1.
    p[:, :, 2] = .05
    p[:, 1, 0], p[:, 2, 0] = -.0127, .0127
    q = np.zeros((n, 14))
    q[:, 6] = 20./93.9
    t = Trace(p, q, np.zeros_like(q), 8, 1, 0., None)
    x = np.array([[k, finger, 0, .002, sign*10., 0, 50., -.05, sign, 0, 0]
                  for k in range(1, len(p)) for sign, finger in [(-1, 1), (1, 2)]])
    return t, Contacts(x, np.full(len(x), "case"), np.zeros(len(x), int), "test")


class InteractionTests(unittest.TestCase):
    def test_tipping_up_a_corner_does_not_count_as_lift(self):
        points = np.array(list(product([0., 40.], [0., 30.], [0., 80.])))
        p = np.zeros((2, 7))
        p[:, 3:] = Rotation.from_euler("x", [0., 90.], degrees=True).as_quat()
        p[:, 2] = [.017, .097]
        h = clearance(p, points, 17.)
        self.assertGreater(h[1], 50.)
        p[1, 3:] = Rotation.from_euler("x", 180., degrees=True).as_quat()
        self.assertAlmostEqual(clearance(p, points, 17.)[1], 0.)

    def test_paired_and_opposed_same_step_required(self):
        t, c = sample()
        clear = np.full(len(t.p), 50.)
        self.assertEqual(Pinch(t, c, 0, 0, "case", clear).hold([1, 30])[1], [])
        c.records[:, 8] = 1.
        self.assertIn("insufficient opposed contacts", Pinch(t, c, 0, 0, "case", clear).hold([1, 30])[1])
        c.records[1::2, 0] = 1
        self.assertIn("interrupted pinch", Pinch(t, c, 0, 0, "case", clear).hold([1, 30])[1])

    def test_wrong_part_adhesion_and_passive_drag(self):
        t, c = sample()
        m, errors = Pinch(t, c, 0, 0, "strap", np.full(len(t.p), 50.)).hold([1, 30])
        self.assertEqual(m["dual_fraction"], 0.)
        self.assertIn("no sustained supported lift", errors)
        t.p[:, 0, 0] = np.linspace(0., .06, len(t.p))
        c.records[:, 7] = -5.
        _, errors = Pinch(t, c, 0, 0, "case", np.zeros(len(t.p))).hold([1, 30])
        self.assertIn("no sustained supported lift", errors)
        self.assertIn("object slipped or rotated in grasp", errors)
        self.assertIn("excess penetration during hold", errors)

    def test_release_lost_before_open_or_stuck_after_open(self):
        t, c = sample()
        t.q[20:, 6] = 1.
        _, errors = Pinch(t, c, 0, 0, "case", np.zeros(len(t.p))).release([18, 22], 30)
        self.assertIn("late contact after release", errors)
        c.records[:, 0] = 1.
        _, errors = Pinch(t, c, 0, 0, "case", np.zeros(len(t.p))).release([18, 22], 30)
        self.assertIn("grasp lost before release", errors)

    def test_inside_moving_bin_requires_all_links(self):
        pose = np.zeros((3, 39, 7))
        pose[:, :, 6] = 1
        pose[:, :, 2] = .02
        pose[:, 10, 2] = 0.
        pose[1:, :, 0] = .3
        pose[1, 19, 0] = 0.
        pose[2, 10, 0] = 0.
        self.assertEqual(inside_bin(pose, 5, 10).tolist(), [True, False, False])

    def test_switch_hysteresis_and_duplicate_trigger(self):
        x = np.array([0., 2.7, 2.5, 3., .8, 3., .7])[:, None]
        self.assertEqual(switches(x, 2.7, .8), dict(events=[[1, 0], [5, 0]], releases=[[4, 0], [6, 0]]))

    def test_missing_evidence_does_not_pass(self):
        case = dict(obs="missing", windows=[dict(id="lift", object="apple", start=10, end=20, arm="left")])
        with patch("v12.interaction.adapter") as fake, tempfile.TemporaryDirectory() as directory:
            fake.return_value.case.return_value = case
            report = evaluate(5, 99, {}, Path(directory))
            self.assertEqual(report["status"], "unknown")
            self.assertEqual(report["rows"][0]["status"], "unknown")


ARCHIVE = ROOT/"outputs/rebuild11/release"


@unittest.skipUnless((ARCHIVE/"task17-159/runs/strict-ep159/states.npz").exists(), "Raw development traces absent")
class RegisteredControls(unittest.TestCase):
    def test_four_archived_controls(self):
        results = {}
        for task, ep in [(5, 99), (17, 157), (17, 159), (39, 487)]:
            run = ARCHIVE/f"task{task:02d}-{ep}/runs/strict-ep{ep}"
            if not (run/"states.npz").exists():
                self.skipTest("Raw development traces absent")
            check = evaluate(task, ep, load(run/"environment.json"), run)
            self.assertEqual(check["status"], "pass" if task == 17 else "fail", check.get("reason", ""))
            results[ep] = {x["stage"]: x for x in check["rows"]}
        self.assertEqual(len(results[157]), 18)
        self.assertEqual(len(results[159]), 10)
        self.assertLess(results[99]["rack_grasp"]["metrics"]["hold"]["peak_clearance_mm"], 1.)
        self.assertIn("excess penetration", results[99]["white_grasp"]["reason"])
        self.assertIn("slipped", results[487]["red_place"]["reason"])
        self.assertEqual(results[487]["black_right"]["status"], "pass")
        self.assertEqual(results[487]["red_right"]["metrics"]["carry"]["dual_fraction"], 0.)
        self.assertEqual(results[487]["yellow_left"]["metrics"]["carry"]["dual_fraction"], 0.)
