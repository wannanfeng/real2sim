"""CPU regressions, including a local CLI test double. Never calls a model."""
from contextlib import redirect_stdout
from copy import deepcopy
import io
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from experiments import harness, runner
from experiments.candidate import check
from experiments.io import EXAMPLES, load, parse, write
from experiments.metric import contacts, response, score
from experiments.report import report, summary


def example(case, label="adapted"):
    return runner.spec(case), load(EXAMPLES/case/(label+".json"))


class FidelityTest(unittest.TestCase):
    def test_missing_vs_observed_absence(self):
        spec, data = example("20-238")
        self.assertEqual(data["events"]["withdraw"], [])
        self.assertTrue(score(spec, data)["accepted"])
        del data["events"]["withdraw"]
        y = score(spec, data)
        self.assertFalse(y["accepted"])
        self.assertLess(y["coverage"], 1)
        self.assertEqual(y["stages"][-1]["interaction"], 0)

    def test_score_cannot_buy_a_pass(self):
        s, x = example("17-170", "raw")
        y = score(s, x)
        self.assertGreater(y["score"], 90)
        self.assertIn("max_base_drift_mm", y["failed"])
        self.assertFalse(y["accepted"])

    def test_missing_collider_and_kinematic_body(self):
        for key in ("active_colliders", "dynamic_bodies", "joint_topology"):
            s, x = example("17-170")
            x["values"][key] = False
            y = score(s, x)
            self.assertEqual(y["score"], 0)
            self.assertEqual(y["invalid"], [key])

    def test_same_command_different_physics(self):
        for case in runner.CASES:
            s, x = example(case)
            _, p = example(case, "stiffer")
            self.assertEqual(x["diagnostics"]["command_sha256"], p["diagnostics"]["command_sha256"])
            self.assertTrue(score(s, x)["accepted"])
            self.assertFalse(score(s, p)["accepted"])
            self.assertGreater(score(s, x)["score"], score(s, p)["score"]+15)
        s, p = example("17-170", "stiffer")
        y = score(s, p)
        self.assertEqual(y["contact_f1"], 1)
        self.assertEqual(y["stages"][0]["interaction"], 0)
        self.assertEqual(y["response"], .6)

    def test_no_contact_no_interaction_credit(self):
        s, x = example("17-170")
        x["events"]["press_1"] = []
        stage = score(s, x)["stages"][0]
        self.assertEqual(stage["response"], 1)
        self.assertEqual(stage["interaction"], 0)

    def test_duplicates_time_and_wrong_pair(self):
        real = [["A-B", 20]]
        def match(obs):
            return contacts(real, obs, 3, [0, 50])
        self.assertEqual(match(real+real)["f1"], 2/3)
        self.assertEqual(match([["A-B", 24]])["credit"], 0)
        self.assertEqual(match([["A-C", 20]])["credit"], 0)
        self.assertEqual(match([["A-B", 23]])["credit"], .5)

    def test_wrap_motion_and_noise(self):
        r = dict(kind="motion", target=[10, 0], tol=5, noise=1, angle_tol_deg=20)
        self.assertEqual(response(r, [10, 0])["credit"], 1)
        self.assertEqual(response(r, [-10, 0])["direction_deg"], 180.)
        self.assertEqual(response(r, [0, 0])["direction_credit"], 0)
        self.assertNotIn("direction_credit", response(dict(r, target=[.5, 0]), [.5, 0]))
        self.assertEqual(response(dict(kind="angle", target=179, tol=2), -179)["error"], 2)

    def test_rule_missing_cannot_renormalize(self):
        s, x = example("20-238")
        baseline = score(s, x)["score"]
        x["values"].pop("turn_yaw_deg")
        y = score(s, x)
        self.assertIn("turn_yaw_deg", y["missing"])
        self.assertFalse(y["accepted"])
        self.assertLess(y["score"], baseline)

    def test_twist_failure_blocks_acceptance(self):
        s, x = example("20-238")
        x["values"]["insertion_integrity"] = False
        y = score(s, x)
        self.assertFalse(y["accepted"])
        self.assertIn("insertion_integrity", y["failed"])

    def test_invalid_reference_and_invalid_data(self):
        s, x = example("17-170")
        s["weights"]["assets"] += .1
        with self.assertRaises(ValueError):
            score(s, x)
        s, x = example("20-238")
        x["values"]["turn_yaw_deg"] = float("nan")
        with self.assertRaises(ValueError):
            score(s, x)
        with self.assertRaises(ValueError):
            parse('{"x": 1, "x": 1}')
        with self.assertRaises(ValueError):
            parse('{"x": NaN}')


FAKE = r'''#!/usr/bin/env python3
# Emulate only the subprocess interface. No final score is returned by this program.
import sys, os, pathlib, json, time
if "--version" in sys.argv:
    print("test-double")
    sys.exit(0)
root = pathlib.Path.cwd()
assert "--json" in sys.argv and "--ephemeral" in sys.argv and "workspace-write" in sys.argv
assert "signals.npz" in sys.stdin.read()
assert not any((root/k).exists() for k in ["reference.json","stages.csv","observation.json","score.json"])
if os.environ.get("TEST_DELAY"):
    time.sleep(5)
valid = {"params":{"stiffness":1200}, "offsets_mm":{}}
invalid = {"params":{"threshold_mm":0.1}, "offsets_mm":{}}
value = invalid if os.environ.get("TEST_FIX") and not (root/"feedback.json").exists() else valid
(root/"candidate.json").write_text(json.dumps(value))
print(json.dumps(dict(type="item.completed",item=dict(type="command_execution"))))
if not os.environ.get("TEST_MISSING"):
    print(json.dumps(dict(type="turn.completed",usage=dict(input_tokens=11,cached_input_tokens=4,output_tokens=7))))
'''


class ControllerTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.tmp = Path(self.temp.name)
        self.plan = load(EXAMPLES/"harness.json")
        self.plan["conditions"] = [self.plan["conditions"][-1]]
        fake = self.tmp/"codex"
        fake.write_text(FAKE)
        fake.chmod(0o700)
        for context in (patch.dict(os.environ, PATH=str(self.tmp)+os.pathsep+os.environ["PATH"]),
                        patch.object(runner, "trusted", return_value={"test":"pinned"}),
                        patch.object(runner, "obs", return_value=EXAMPLES/"wire20.npz"),
                        redirect_stdout(io.StringIO())):
            context.__enter__()
            self.addCleanup(context.__exit__, None, None, None)

    def generate(self):
        out = self.tmp/"trial"
        runner.generate(self.plan, out, allow_codex=True)
        _, jobs, receipt = runner.unfreeze(out)
        return out, jobs[0], receipt

    def test_unsupported_edits(self):
        for obj in [
            dict(params={"threshold_mm": .1}, offsets_mm={}),
            dict(params={"cap_mass": True}, offsets_mm={}),
            dict(params={"stiffness": float("inf")}, offsets_mm={}),
            dict(params={}, offsets_mm={"left": [0, 26]}),
            dict(params={}, offsets_mm={}, object_trajectory=[]),
        ]:
            with self.assertRaises(ValueError):
                check("17-170", obj)

    def test_preview_and_default_offline(self):
        with self.assertRaises(ValueError):
            runner.generate(self.plan, self.tmp/"trial")
        self.plan["conditions"] = load(EXAMPLES/"harness.json")["conditions"]
        runner.generate(self.plan, self.tmp/"preview", prepare=True)
        jobs = self.tmp/"preview/jobs"
        self.assertEqual(len(list(jobs.iterdir())), 6)
        self.assertEqual({p.name for p in (jobs/"17-170-vanilla-001/public").iterdir()},
                         {"signals.npz", "input.json", "request.txt"})
        self.assertTrue((jobs/"17-170-one_pass-001/public/probe.py").exists())
        self.assertTrue((jobs/"17-170-one_pass-001/public/SKILL.md").exists())
        self.assertFalse((self.tmp/"preview/freeze.json").exists())

    def test_contract_repair_and_frozen_output(self):
        with patch.dict(os.environ, TEST_FIX="1"):
            out, job, receipt = self.generate()
        self.assertEqual(len(job["record"]["calls"]), 2)
        self.assertEqual(job["record"]["calls"][0]["tokens"], 18)
        self.assertEqual(job["candidate"]["params"]["stiffness"], 1200)
        with self.assertRaises(ValueError):
            runner.unfreeze(out, "wrong")
        (out/"jobs"/job["id"]/"frozen.json").write_text("{}")
        with self.assertRaises(ValueError):
            runner.unfreeze(out, receipt)

    def test_no_best_of(self):
        self.plan["conditions"][0]["stop_when_valid"] = False
        out, job, _ = self.generate()
        self.assertEqual(len(job["record"]["calls"]), 3)
        with self.assertRaises(FileExistsError):
            runner.generate(self.plan, out, allow_codex=True)

    def test_missing_usage(self):
        with patch.dict(os.environ, TEST_MISSING="1"):
            _, job, _ = self.generate()
        self.assertNotIn("candidate", job)

    def test_token_budget(self):
        self.plan["budget"]["tokens"] = 17
        _, job, _ = self.generate()
        self.assertEqual(job["record"]["error"], "token_budget")
        self.assertNotIn("candidate", job)

    def test_wall_budget(self):
        self.plan["budget"]["wall_s"] = 1
        with patch.dict(os.environ, TEST_DELAY="1"):
            _, job, _ = self.generate()
        self.assertEqual(job["record"]["error"], "timeout")

    def test_report_includes_failures_and_blocks_action_mismatch(self):
        out = self.tmp/"demo"
        rows, receipt = runner.demo(out)
        report(out, rows, receipt, "test")
        self.assertEqual(len(load(out/"report/results.json")["runs"]), 10)
        self.assertTrue((out/"report/index.html").exists())
        baseline = rows[2]
        failure = dict(baseline, score=0., coverage=0., accepted=False, error="timeout")
        stats = summary([baseline, failure])[0]
        self.assertEqual(stats["macro_pass"], .5)
        self.assertAlmostEqual(stats["macro_crf"], baseline["score"]/2)
        bad = deepcopy(baseline)
        bad["diagnostics"]["command_sha256"] = "changed"
        with self.assertRaises(ValueError):
            summary([baseline, bad])


if __name__ == "__main__":
    unittest.main()
