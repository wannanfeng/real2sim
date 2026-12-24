"""Independent tests for registered source checks and the physical asset gate."""
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import unittest
from importlib.util import find_spec
import numpy as np

from experiments.io import ROOT, load, sha, write
from v11 import strict
from v12 import assets
from v12 import asset_geometry as geo


class SurfaceTests(unittest.TestCase):
    def setUp(self):
        self.pieces = [geo.box([x, 0., 0.], [6., 8., 10.]) for x in (-8., 8.)]
        self.original = geo.surface(self.pieces)

    def test_exact_geometry(self):
        detail, violations = geo.compare(self.original, self.pieces, "prop")
        self.assertFalse(violations)
        self.assertAlmostEqual(detail["hull_volume_sum_cm3"], .96)
        self.assertAlmostEqual(detail["projections"]["z"]["envelope_delta_fraction"], 0.)
        self.assertLess(detail["surface_error"]["collider_to_source"]["p95_mm"], 1.e-7)

    def test_filled_aperture_at_identical_extent(self):
        filled = [geo.box([0., 0., 0.], [22., 8., 10.])]
        detail, violations = geo.compare(self.original, filled, "prop")
        self.assertAlmostEqual(detail["face_mm"], 0.)
        self.assertIn("z.extra_fraction", violations)
        self.assertGreater(detail["projections"]["z"]["envelope_delta_fraction"], .5)
        # A single bin hull blocks the free interior without changing its bounds.
        bin_hull = [geo.box([0., 0., 55.], [285., 170., 110.])]
        self.assertEqual(geo.openings("blue_bin", bin_hull)["interior"]["blocked"], 27)

    def test_shift_and_scale(self):
        scaled = [x*1.5 for x in self.pieces]
        detail, violations = geo.compare(self.original, scaled, "prop")
        self.assertIn("face_mm", violations)
        self.assertAlmostEqual(detail["face_mm"], 5.5)
        self.assertAlmostEqual(geo.support_error(self.pieces[0], self.pieces[0]+[2.,0.,0.]), 2.)

    def test_finger_closure_sign(self):
        piece = geo.box([0., 0., 2.5], [5., 15., 17.])
        v = geo.surface([piece])
        left = geo.pad_face(v, [piece+[1.,0.,0.]], 0)
        right = geo.pad_face(v, [piece+[1.,0.,0.]], 1)
        self.assertAlmostEqual(left["median_inward_mm"], 1.)
        self.assertAlmostEqual(right["median_inward_mm"], -1.)

    def test_unsupported_and_incomplete(self):
        self.assertEqual(assets.evaluate(999, 1, {})["status"], "fail")
        with patch("v12.assets.src.items", side_effect=FileNotFoundError("No reference mesh")):
            self.assertEqual(assets.evaluate(17, 159, {})["status"], "unknown")

    def test_worker_capture_restores_constructor(self):
        @contextmanager
        def original(*args):
            yield

        class Batch:
            def __init__(self):
                self.n = 1
                self.st = object()
                self.sid = SimpleNamespace(ToLongInt=lambda: 1)
                self.body = SimpleNamespace(get_masses=lambda:np.array([.15, .12]))
                self.order = np.array([1, 0])

        engine = SimpleNamespace(Batch=Batch)
        with TemporaryDirectory() as folder, patch.object(strict, "motion", original), \
                patch.object(assets, "capture", return_value={"D0": [[0., 1., 2.]]}):
            out = Path(folder)
            (out/"construction.usdc").write_bytes(b"reset")
            with assets.capture_run(17, 159, out):
                with strict.motion(159, out, None, None, engine, 6, 8):
                    engine.Batch()
            packet = load(out/assets.COOK)
            self.assertIs(engine.Batch, Batch)
            self.assertIs(strict.motion, original)
            self.assertEqual(packet["mass_kg"], [.12, .15])
            self.assertEqual(packet["construction_sha256"], sha(out/"construction.usdc"))


class LocalAssetTests(unittest.TestCase):
    @unittest.skipUnless((ROOT/"assets/i2rt/sources.json").exists() and
                         assets.src.watch.WHEEL.exists(), "Requires the local asset mirror")
    def test_all_local_sources(self):
        for task, ep, rows in ((17,159,10), (17,157,10), (39,487,16), (5,99,8)):
            if task == 5 and not assets.src.hang.HOME.exists():
                continue
            path = ROOT/f"examples/v11/resets/{task:02d}-{ep}.json"
            if not path.exists():
                continue
            report = assets.evaluate(task, ep, load(path))
            self.assertEqual(report["status"], "pass", report)
            self.assertEqual(len(report["rows"]), rows)
            self.assertEqual(len({r["object"] for r in report["rows"]}), rows)

    @unittest.skipUnless((ROOT/"outputs/rebuild11/release").exists() and find_spec("pxr"), "Requires historical Isaac output and USD")
    def test_shell_and_filtered_pair_mutations(self):
        from pxr import Usd, UsdGeom, UsdPhysics as P
        run = ROOT/"outputs/rebuild11/release/task17-159/runs/strict-ep159"
        if not run.is_dir():
            self.skipTest("Missing complete local replay")
        stage = Usd.Stage.Open(str(run/"construction.usdc"))
        # Edit the in-memory session only. Do not modify the recorded stage.
        stage.SetEditTarget(stage.GetSessionLayer())
        self.assertEqual(len(assets._shells(stage)), 16)
        self.assertEqual(len(assets._filtered(stage, 17)), 4)
        body = stage.GetPrimAtPath(assets.BASE+"D06")
        P.FilteredPairsAPI(body).GetFilteredPairsRel().AddTarget(assets.BASE+"D00")
        with self.assertRaisesRegex(ValueError, "filtered collision pair"):
            assets._filtered(stage, 17)
        shell = stage.GetPrimAtPath(assets.BASE+"K07/surface")
        UsdGeom.Xformable(shell).AddScaleOp().Set((1.1, 1., 1.))
        with self.assertRaisesRegex(ValueError, "Incorrect YAM shell"):
            assets._shells(stage)

    @unittest.skipUnless((ROOT/"outputs/rebuild11/release").exists() and find_spec("pxr"), "Requires historical Isaac output and USD")
    def test_mismatched_snapshot_is_rejected(self):
        run = ROOT/"outputs/rebuild11/release/task17-159/runs/strict-ep159"
        if not run.is_dir():
            self.skipTest("Missing complete local replay")
        with TemporaryDirectory() as name:
            dst = Path(name)
            (dst/"construction.usdc").write_bytes((run/"construction.usdc").read_bytes())
            write(dst/assets.COOK, dict(task=17, episode=159, construction_sha256="changed"))
            result = assets.evaluate(17, 159, load(run/"environment.json"), dst)
            self.assertEqual(result["status"], "fail")
            self.assertIn("Wrong PhysX snapshot", result["rows"][0]["reason"])
