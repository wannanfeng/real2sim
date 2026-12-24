"""Offline, immutable-report tests without Isaac or the dataset mirror."""
import csv
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from experiments.io import write, sha
from v13 import viewer


class ViewerTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.folder = self.root/"reviews"/"trial"
        self.payload = "</script><script>alert(1)</script>"
        self.row = dict(id="trial", episode=159, split="development", owner="expert",
                        operator="baseline", run="physical", verdict=dict(
                            score=.83, status="provisional", strict_verified=True, accepted=False))
        self.summary = dict(task=17, version="test", rows=[self.row],
                            selected={"one":["trial"]}, decisions=[], freeze="abcd")
        check = dict(object="left", source="frame zero", status="fail", reason=self.payload,
                     metrics={"overhead_px":7.5})
        write(self.folder/"quality.json", dict(episode=159, gates={"initial":{"rows":[check]}}))
        write(self.folder/"graph.json", dict(task=17, episode=159, events=[], edges=[]))
        self.row["proofs"] = {p.name:sha(p) for p in self.folder.iterdir()}

    def test_embedded_receipts_and_csv(self):
        file = viewer.save(self.root, self.summary)
        text = file.read_text()
        self.assertNotIn(self.payload, text)
        self.assertNotIn("__REVIEW_PAYLOAD__", text)
        blob = re.search(r'id="source">(.*?)</script>', text).group(1)
        row = json.loads(blob)["rows"][0]
        self.assertFalse(row["verdict"]["accepted"])
        self.assertNotIn("probe", row)
        self.assertEqual(row["quality"]["gates"]["initial"]["rows"][0]["reason"], self.payload)
        with (file.parent/"checks.csv").open(newline="") as f:
            r, = csv.DictReader(f)
        self.assertEqual(r["episode"], "159")
        self.assertEqual(json.loads(r["metrics"])["overhead_px"], 7.5)
        self.assertEqual(r["reason"], self.payload)

    def test_reject_changes(self):
        (self.folder/"graph.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "Changed review"):
            viewer.save(self.root, self.summary)
        self.row["id"] = "../trial"
        with self.assertRaisesRegex(ValueError, "Invalid trial"):
            viewer.save(self.root, self.summary)

    def test_custom_destination_and_unavailable(self):
        self.row.update(id="interrupted", proofs={}, verdict={"status":"invalid", "error":"No data"})
        path = viewer.save(self.root, self.summary, self.root/"portable")
        self.assertEqual(path, self.root/"portable"/"index.html")
        self.assertIn("No data",path.read_text())

    def test_foreign_trial(self):
        self.row["episode"] = 157
        with self.assertRaisesRegex(ValueError,"Episode mismatch"):
            viewer.save(self.root,self.summary)
        self.row["episode"] = 159
        self.summary["task"] = 39
        with self.assertRaisesRegex(ValueError,"another task"):
            viewer.save(self.root,self.summary)


if __name__=="__main__":
    unittest.main()
