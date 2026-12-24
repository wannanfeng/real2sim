"""Static search does not control robot motion or alter the shared world."""
from copy import deepcopy
from itertools import product
import unittest

import numpy as np

from experiments.io import ROOT,load,digest
from v13 import calibration,contact

class ContactGeometry(unittest.TestCase):
    def test_sat_sign(self):
        v=np.array(list(product((-1.,1.),repeat=3)))
        d=contact._separation(contact._axes(),v,v,np.array([[0.,0.,0.],[3.,0.,0.]]))
        self.assertAlmostEqual(d[0],-2.)
        self.assertAlmostEqual(d[1],1.)

    def test_transfer_forbidden(self):
        env=load(ROOT/"examples/v11/resets/17-159.json")
        for f in (None,{},dict(episode=159,validated=False),dict(episodes=[157],validated=True)):
            self.assertEqual(contact.propose(17,159,env,f,{},{}),[])

    def test_no_relocation_after_miss(self):
        from v11 import watch
        case=watch.case(487)
        entries=[dict(stage=w["id"],object=w["object"],status="fail") for w in case["windows"]]
        rows=list(contact._first(39,487,case,dict(gates=dict(interaction=dict(rows=entries))),dict(events=entries)))
        self.assertTrue(rows)
        self.assertNotIn(7,[x[0] for x in rows])
        self.assertEqual(sum(x[0]==2 for x in rows),1)
        self.assertEqual([w["id"] for i,w,_ in rows if i==6],["red_right"])


class ContactRecords(unittest.TestCase):
    def inspect(self,task,ep):
        path=ROOT/f"outputs/quality12/run03-{ep}/runs/strict-ep{ep}"
        if not path.is_dir():self.skipTest("Requires registered observations")
        env=load(path/"environment.json")
        review=load(path/"quality.json")
        graph=dict(task=task,episode=ep,environment_sha256=digest(env),
                   events=review["gates"]["interaction"]["rows"])
        fit=calibration.fit(task,ep,env)
        self.assertTrue(fit["validated"])
        if task==5:
            self.assertEqual(contact.propose(task,ep,env,fit,review,graph),[])
            env=calibration.propose(task,ep,env,fit)[0]
        old=deepcopy(env)
        result=contact.propose(task,ep,env,fit,review,graph)
        self.assertEqual(env,old)
        self.assertTrue(result)
        for r in result:
            changed=r["environment"]
            idx=contact.pose.NAMES[task].index(r["object"])
            self.assertEqual([i for i,(a,b) in enumerate(zip(old["layout"],changed["layout"])) if a!=b],[idx])
            self.assertEqual(changed["model"],old["model"])
            self.assertEqual(changed["table_mm"],old["table_mm"])
            self.assertLess(r["evidence"]["score_after"],r["evidence"]["score_before"])
            self.assertEqual(calibration.evaluate(task,ep,changed,fit)["rows"][idx]["status"],"pass")
        return result[0]

    def test_post(self):
        self.assertEqual(self.inspect(5,99)["object"],"rack")

    def test_case(self):
        self.assertEqual(self.inspect(39,487)["object"],"red_band_watch")

    def test_repeated_cap(self):
        task,ep=17,159
        path=ROOT/f"outputs/quality12/run03-{ep}/runs/strict-ep{ep}"
        if not path.is_dir():self.skipTest("Requires registered observations")
        env=load(path/"environment.json")
        review=load(path/"quality.json")
        graph=dict(task=task,episode=ep,environment_sha256=digest(env),
                   events=review["gates"]["interaction"]["rows"])
        fit=calibration.fit(task,ep,env)
        self.assertEqual(contact.propose(task,ep,env,fit,review,graph),[])
        graph["events"][0]["status"]="fail"
        result=contact.propose(task,ep,env,fit,review,graph)
        for r in result:
            self.assertEqual(r["object"],"left")
            self.assertGreater(len(r["evidence"]["recorded_frames"]),3)


if __name__=="__main__":unittest.main()
