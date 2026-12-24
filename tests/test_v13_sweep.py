"""Attested press-contact reset search and negative controls."""
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch
import unittest

from experiments.io import ROOT,load,digest
from v13 import sweep,calibration
from v11 import environment


class TrustRegionTests(unittest.TestCase):
    def test_no_unrelated_task(self):
        self.assertEqual(sweep.propose(39,487,{},None,{}),[])
        self.assertEqual(sweep.propose(5,99,{},None,{}),[])

    def test_unobserved_transfer(self):
        self.assertEqual(sweep.propose(17,159,{},dict(validated=False),{}),[])
        self.assertEqual(sweep.propose(17,159,{},dict(validated=True,episodes=[157]),{}),[])

    def test_binding(self):
        with self.assertRaises(ValueError):
            sweep.propose(17,159,{},dict(validated=True,episode=159),dict(task=17,episode=159,environment="fake"))

    def test_unobserved_contact(self):
        case=dict(windows=[dict(id="press",object="confirm",start=3,end=7,button=2)])
        row=dict(stage="press",object="confirm",start=3,end=7,status="unknown",metrics={})
        self.assertIsNone(sweep._residuals([row],case))
        row["status"]="pass"
        self.assertIsNone(sweep._residuals([row],case))
        row["end"]=8
        with self.assertRaises(ValueError):sweep._residuals([row],case)


@unittest.skipUnless((ROOT/"outputs/quality12/run03-159/runs/strict-ep159/quality.json").is_file(),
                    "Full local press benchmark unavailable")
class PressFixture(unittest.TestCase):
    def test_source_only_proposals(self):
        root=ROOT/"outputs/quality12/run03-159/runs/strict-ep159"
        env=load(root/"environment.json")
        report=load(root/"quality.json")
        frozen=digest([env,report])
        fit=calibration.fit(17,159,env)
        options=sweep.propose(17,159,env,fit,report)
        self.assertTrue(options)
        self.assertEqual(digest([env,report]),frozen)
        for item in options:
            new=item["environment"]
            environment.validate(17,159,new)
            self.assertEqual(new["model"],env["model"])
            self.assertEqual(new["table_mm"],env["table_mm"])
            self.assertEqual(new["layout"][1:],env["layout"][1:])
            self.assertEqual(len(item["evidence"]["predicted_peak_mm"]),10)
            self.assertGreater(item["evidence"]["overhead_improvement_mm"],0.)
            self.assertEqual(item["object"],"left")
            self.assertTrue(all(2.7<=v<=5.5 for v in item["evidence"]["predicted_peak_mm"]))


if __name__=="__main__":unittest.main()
