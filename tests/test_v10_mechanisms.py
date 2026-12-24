"""CPU tests of the v10 task adapters. No simulator or model is started."""
from contextlib import nullcontext
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from experiments.io import load
from v10 import hang, strict, watch


class WatchReplay(unittest.TestCase):
    def test_both_episodes_replay_exact_follower_samples(self):
        signatures = {
            487: "88561e79e21e1391adf9ab04cb555e5df27c8413d78dff3333cff3eb4276a4c5",
            486: "7ef033009215bb7441a3d388e0ce5981e710704e0fb96c5615e57f1769e4193f",
        }
        for ep, signature in signatures.items():
            with self.subTest(ep=ep):
                case = watch.case(ep)
                self.assertEqual(case["stream"], "strict-state")
                self.assertEqual(case["fixed"]["extra_hold_frames"], 0)
                q = strict.source(case["obs"])
                initial, commands = watch.commands(ep)
                np.testing.assert_array_equal(initial, q[0])
                np.testing.assert_array_equal(commands, q[1:])
                self.assertEqual(strict.signature(commands), signature)
                model = {k: v["default"] for k, v in case["parameters"].items()}
                cfg = watch._config(ep, model)
                self.assertEqual(cfg["mode"], "measured")
                self.assertEqual(set(cfg), {"params", "initial", "mode", "episode", "geometry"})
                self.assertEqual(cfg["initial"], watch.layout(ep))

    def test_watch_requires_no_leader_channels(self):
        ep = 487
        q = strict.source(watch.source(ep) / "obs.npz")
        with patch.object(np, "load", return_value=nullcontext({"q": q})):
            initial, commands = watch.commands(ep)
        np.testing.assert_array_equal(np.vstack([initial, commands]), q)

    def test_missed_case_and_dropped_link(self):
        # Synthetic positions for the retention predicate only.
        ep = 486
        ann = load(watch.source(ep) / "annotations.json")
        event = ann["events"][0]
        ann["events"] = [event]
        rec = dict(id=event["id"], dual_part_fraction=0., opposed_fraction=0.,
                   opposed_normal_fraction=None, longest_dropout_ms=1000., peak_lift_mm=0.,
                   other_pinch_ms=0., post_release_clear=True, carry_width_mm=30.)
        poses = np.zeros(((ann["frames"]-1)*8+1, 39, 7))
        poses[:, :, 6] = 1.
        poses[:, 5, 2] = .05
        poses[:, 15:23, 2] = .05
        poses[-1, 22, 2] = -.2
        probes, _ = watch._probes(ep, ann, [rec], {"values": {}}, poses)
        values = {p["id"]: p["value"] for p in probes}
        self.assertIsNone(values["black_right_surface_error"])
        self.assertIsNone(values["black_right_opposed_normals"])
        self.assertEqual(values["black_right_two_pad_duty"], 0.)
        self.assertEqual(values["black_right_bin_retention"], 80/81)


@unittest.skipUnless((hang.DATA / "manifest.json").is_file() and (hang.HOME / "assets/i2rt").is_dir(),
                     "Requires the optional Task 05 assets and source packet")
class MugReplay(unittest.TestCase):
    def test_solve_uses_empty_adapter_and_ends_at_last_sample(self):
        case = hang.case(99)
        self.assertEqual(case["stream"], "strict-state")
        self.assertEqual(case["fixed"]["extra_hold_frames"], 0)
        q = strict.source(case["obs"])
        self.assertEqual(q.shape, (984, 14))
        self.assertEqual(strict.signature(q[1:]),
                         "9367c301db23124372a8f27ade9392e52a9565e18cdaec1689bbceb44d2b6ee9")
        model = {k: v["default"] for k, v in case["parameters"].items()}
        physical, engine = SimpleNamespace(solve=Mock()), SimpleNamespace()
        out = Path.cwd()
        with (patch.object(hang, "_modules", return_value=nullcontext()),
              patch.dict(sys.modules, solve=physical, world=engine),
              patch.object(strict, "motion", return_value=nullcontext()) as motion):
            hang.solve(99, out, model)
        motion.assert_called_once_with(99, out, Path(case["obs"]), physical, engine, 3, 16)
        physical.solve.assert_called_once_with(out, "measured", [], last=983, extend=0, audit=True,
                                               overrides=model)

    def test_stationary_cup_has_no_swing_times(self):
        try:
            from scipy.spatial.transform import Rotation  # noqa: F401
        except (ImportError, ValueError) as exc:
            self.skipTest(f"SciPy unavailable: {exc}")
        poses = np.zeros((984, 3, 7))
        poses[:, :, :3] = np.asarray(load(hang.CORE / "layout.json"))[:, :3] / 1000
        poses[:, :, 6] = 1.
        with hang._modules():
            probes = hang._probes(hang._optical(poses))
        values = {p["id"]: p["value"] for p in probes}
        self.assertEqual(values["swing_cycles"], 0)
        self.assertIsNone(values["rack_onset"])
        for k in range(1, 4):
            self.assertIsNone(values[f"swing_peak_{k}"])


if __name__ == "__main__":
    unittest.main()
