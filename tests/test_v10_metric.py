"""Offline CRF-v3 controls. All receipts here are synthetic test data."""
from copy import deepcopy
import json
import unittest

from experiments import metric as v1
from experiments.io import ROOT, load
from v9 import metric as v2
from v10 import metric


def fixture_receipt(obs, case):
    """Supply a complete synthetic receipt for a unit test, never a real replay."""
    task, ep = case["task"], case["episode"]
    frames = obs["spec"].get("frames", 1500)
    sub = 16 if task == 5 else 8
    case.update(stream="strict-state", fixed={"source_frames": frames},
                obs_sha256=obs["spec"].get("obs_sha256", "a"*64))
    obs["command_sha256"] = "b"*64
    obs["strict"] = dict(verified=True, source="observation.state", episode=ep,
                         frames=frames, substeps=(frames-1)*sub, hz=sub*30, hold_frames=0,
                         interpolation="linear joint space", commands_sha256="b"*64,
                         state_sha256="c"*64, obs_sha256=case["obs_sha256"],
                         dynamic_object_bodies={17: 8, 39: 35, 5: 3}[task],
                         max_joint_error_rad=0., max_grip_error=0., max_tcp_error_mm=0.,
                         max_driver_error_mm=0., max_pad_error_mm=0., max_rotation_deg=0.)
    obs["initial"] = dict(verified=True, independent=False, position_max_mm=0.,
                          rotation_max_deg=0., source="test layout")
    return obs, case


def press():
    def exact(key, target=True):
        return dict(id=key, kind="exact", target=target, require=True)

    case = dict(task=17, episode=1, windows=[])
    spec = dict(case="17-1", version=v1.VERSION, weights=v1.DEFAULT, pass_at=80,
                assets=[exact("collider")], protection=[], goal=[exact("reset")], stages=[])
    data = dict(case="17-1", events={}, values=dict(collider=True, reset=True))
    for key, limit in (("max_base_drift_mm", 3.), ("max_tilt_deg", 4.)):
        spec["protection"].append(dict(id=key, kind="max", target=limit, tol=limit, require=True))
        data["values"][key] = 0.
    probes = []
    for i in range(4):
        name = f"press_{i}"
        case["windows"].append(dict(id=name, button=0, peak_frame=50*i, off_center_mm=15 if not i else 0))
        events = [["left", 10]]
        spec["stages"].append(dict(id=name, events=events, window=[0, 20], tol_frames=3,
                                  response=[exact(name+"_triggers", [0])], source="test"))
        data["events"][name] = deepcopy(events)
        data["values"][name+"_triggers"] = [0]
        probes.append(dict(id=name+".reset", object="base", stage=name, unit="mm",
                           required=True, origin="guard", source="test", kind="abs",
                           value=0., target=0., tol=1.))
    return fixture_receipt(dict(spec=spec, data=data, probes=probes), case)


def archived(task, run):
    folder = ROOT/f"examples/v9/task{task}"
    if not (folder/"protocol.json").exists():
        raise unittest.SkipTest("Optional v9 archive unavailable")
    obs = load(folder/"runs"/run/"measurement.json")
    ep = obs["spec"]["case"].split("-")[-1]
    return obs, load(folder/"protocol.json")["evidence"][ep]["case"]


class ReplayMetric(unittest.TestCase):
    def test_integrity_and_baselines(self):
        obs, case = press()
        original = deepcopy(obs)
        v = metric.evaluate(obs, case)
        self.assertEqual(obs, original)
        self.assertEqual(v, metric.evaluate(obs, case))
        self.assertEqual(v["legacy_score"], v1.score(obs["spec"], obs["data"])["score"])
        self.assertEqual(v["v2_score"], v2.evaluate(obs, case)["score"])
        self.assertEqual(v["score"], 90.)
        self.assertTrue(v["accepted"])
        self.assertEqual(v["physical_validation"]["status"], "unverified")
        self.assertIsNone(v["parts"]["physical"])
        self.assertEqual(v["parts"]["initial"], .95)
        self.assertAlmostEqual(v["coverage"], .85)
        self.assertAlmostEqual(sum(v["effective_weights"].values()), 1.)
        self.assertEqual(v["effective_weights"]["physical"], 0.)
        json.dumps(v, allow_nan=False)
        del obs["initial"]
        v = metric.evaluate(obs, case)
        self.assertFalse(v["accepted"])
        self.assertIsNone(v["parts"]["initial"])
        self.assertEqual(v["score"], 75.)

    def test_missing_or_inconsistent_receipt(self):
        obs, case = press()
        proof = obs.pop("strict")
        self.assertEqual(metric.evaluate(obs, case)["score"], 0)
        for key in proof:
            with self.subTest(key=key):
                obs["strict"] = {k: v for k, v in proof.items() if k != key}
                self.assertEqual(metric.evaluate(obs, case)["status"], "invalid")
        for key, value in (("verified", 1), ("verified", False), ("source", "action"),
                           ("commands_sha256", "e"*64), ("obs_sha256", "d"*64),
                           ("max_joint_error_rad", .00001), ("max_grip_error", .1),
                           ("max_pad_error_mm", .02), ("hold_frames", 1), ("hz", 480)):
            with self.subTest(key=key):
                obs["strict"] = dict(proof, **{key:value})
                v = metric.evaluate(obs, case)
                self.assertEqual(v["score"], 0)
                self.assertIsNone(metric.rank([v]))
        obs["strict"] = proof
        obs["data"]["values"]["collider"] = False
        self.assertEqual(metric.evaluate(obs, case)["score"], 0)

    def test_quartic_guards_and_priority(self):
        obs, case = press()
        self.assertEqual(metric.quartic(1e100), 0.)
        for drift, tilt in ((3., 0.), (3., 8.), (15., 2.), (1e10, 1.)):
            obs["data"]["values"].update(max_base_drift_mm=drift, max_tilt_deg=tilt)
            v = metric.evaluate(obs, case)
            self.assertAlmostEqual(v["score"], 100*metric.quartic(max(drift/3, tilt/4)))
            self.assertFalse(v["accepted"])
            json.dumps(v, allow_nan=False)
        obs, case = press()
        obs["probes"][0]["value"] = 2.
        v = metric.evaluate(obs, case)
        self.assertAlmostEqual(v["stages"]["press_0"]["probes"][0]["credit"], 1/17)
        hard, easy = deepcopy(obs), deepcopy(obs)
        hard["data"]["events"]["press_0"] = []
        easy["data"]["events"]["press_1"] = []
        self.assertLess(metric.evaluate(hard, case)["score"], metric.evaluate(easy, case)["score"])
        self.assertEqual(metric.signature(hard), v["signature"])

    def test_missed_interaction_and_unknown_channel(self):
        obs, case = press()
        obs["data"]["values"]["press_1_triggers"] = []
        missed = metric.evaluate(obs, case)
        self.assertIn("missed_trigger", missed["caps"])
        self.assertLessEqual(missed["score"], 49.)
        obs["data"]["events"]["press_1"] = []
        known = metric.evaluate(obs, case)
        self.assertLess(known["score"], missed["score"])
        self.assertGreater(known["score"], 0.)
        self.assertIsNotNone(metric.rank([known]))
        del obs["data"]["events"]["press_1"]
        unknown = metric.evaluate(obs, case)
        self.assertIn("contact/press_1", unknown["missing"])
        self.assertIsNone(metric.rank([unknown]))
        obs, case = press()
        obs["probes"][0]["value"] = None
        self.assertEqual(metric.evaluate(obs, case)["status"], "invalid")

    def test_source_separate_from_physical_gates(self):
        obs, case = press()
        obs["spec"]["instruction_supported"] = False
        v = metric.evaluate(obs, case)
        self.assertIn("unsupported_instruction", v["source_issues"])
        self.assertFalse(v["failed"])
        self.assertFalse(v["accepted"])

    def test_physical_labels_and_geometric_mean(self):
        obs, case = press()
        obs["initial"]["independent"] = True
        obs["spec"]["physical_reference"] = [dict(id="mass", target=10., tol=1., unit="g",
                                                 verified=True, independent=True, source="test scale")]
        obs["data"]["physical"] = dict(mass=11.)
        v = metric.evaluate(obs, case)
        self.assertEqual(v["physical_validation"]["coverage"], 1.)
        self.assertAlmostEqual(v["score"], 100*.5**.15)
        obs["spec"]["physical_reference"][0]["independent"] = False
        with self.assertRaises(ValueError):
            metric.evaluate(obs, case)

    def test_watch_non_events_and_archive_rejection(self):
        obs, case = archived(39, "test-k1-ep486")
        self.assertEqual(metric.evaluate(obs, case)["score"], 0.)
        fixture_receipt(obs, case)
        v = metric.evaluate(obs, case)
        self.assertEqual(v["status"], "provisional")
        self.assertFalse(v["missing"])
        self.assertIn("dynamics/black_right_opposed_normals", v["conditional_missing"])
        self.assertIn("yellow_left_transfer_surface_p95_mm", v["failed"])
        self.assertIn("missed_grasp", v["caps"])
        obs["data"]["values"]["black_right_dual_part_fraction"] = 1.
        self.assertEqual(metric.evaluate(obs, case)["status"], "invalid")

    def test_mug_missing_peak_needs_explicit_non_event(self):
        obs, case = fixture_receipt(*archived(5, "nominal-ep99"))
        for p in obs["probes"]:
            if p["id"] in ("rack_onset", "swing_peak_2"):
                p["value"] = None
        self.assertEqual(metric.evaluate(obs, case)["status"], "invalid")
        obs["diagnostics"]["rack"]["onset_observed"] = False
        obs["diagnostics"]["white_mug"]["peak_observed"] = [True, False, True]
        v = metric.evaluate(obs, case)
        self.assertEqual(v["status"], "provisional")
        self.assertCountEqual(v["conditional_missing"], ["dynamics/rack_onset", "dynamics/swing_peak_2"])
        self.assertFalse(v["accepted"])


if __name__ == "__main__":
    unittest.main()
