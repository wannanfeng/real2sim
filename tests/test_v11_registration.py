"""Adversarial checks of the static calibration contract and normalized paired scores."""
from pathlib import Path
from copy import deepcopy
import unittest
from experiments.io import load,ROOT
from v11 import agent,evidence,strict,environment,metric,priors,registration,seeding,driver,press,watch
from v10 import metric as historical


class Registration(unittest.TestCase):
    def setUp(self):
        self.c=press.case(159)
        self.base=environment.baseline(17,159)
        self.prior=registration.extend(priors.catalogue(self.c))
        self.r=load(ROOT/'examples/v11/resets/17-159.json')

    def test_resets_cannot_rewrite_motion_or_geometry(self):
        environment.validate(17,159,self.r)
        for key in ("state","knots","robot","force","timing","threshold","adhesion"):
            with self.assertRaises(ValueError):environment.validate(17,159,dict(self.r,**{key:[]}))
        for bad in (float("nan"),True,14.001,-18.):
            with self.assertRaises(ValueError):environment.validate(17,159,dict(self.r,table_mm=bad))
        for index,col,offset in [(0,2,.001),(0,0,50.),(0,3,2.),(3,0,1.)]:
            r=deepcopy(self.r);r["layout"][index][col]+=offset
            with self.assertRaises(ValueError):environment.validate(17,159,r)
        u=seeding.encode(self.prior,self.base,self.r)
        with self.assertRaises(ValueError):priors.validate(self.prior,dict(u,action=1.))
        with self.assertRaises(ValueError):priors.validate(self.prior,dict(u,left_dx_mm=16.,left_dy_mm=16.))
        actual=registration.decode(self.prior,self.base,u,self.r["evidence"])
        self.assertEqual(actual,self.r)
        self.assertEqual(self.base,environment.baseline(17,159))

    def test_frozen_registration_is_not_transferred_as_an_absolute_pose(self):
        m=seeding.encode(self.prior,self.base,self.r)
        other=environment.baseline(17,157)
        out=registration.decode(self.prior,other,m,"One shared development model")
        self.assertNotEqual(out["layout"],self.r["layout"])
        self.assertEqual(out["table_mm"],self.r["table_mm"])
        self.assertAlmostEqual(out["layout"][0][0]-other[0][0],m["left_dx_mm"])

    def test_single_episode_and_multishot_scope(self):
        single=driver.schedule(17,[1],focus=159)
        self.assertEqual(single["roles"],{"expert-1":[159]})
        self.assertEqual(single["panels"],{"1":[]})
        multi=driver.schedule(17,[1,2,3])
        self.assertEqual(multi["roles"]["master-2"],[161,159])
        self.assertEqual(len(multi["tests"]),7)
        with self.assertRaises(ValueError):driver.schedule(17,[2],focus=159)

    def test_related_bins_match_registered_targets_and_missing_objects_stay_fixed(self):
        for ep in (486,487):
            c=watch.case(ep)
            a=load(watch.source(ep)/"annotations.json")
            fields=registration.extend(priors.catalogue(c),c["windows"])["parameters"]
            eligible=set()
            for event,w in zip(a["events"],c["windows"],strict=True):
                targets={**a["other_target_bins"],**a["target_bins"]}
                dest=watch.NAMES[targets[str(event['object'])]]
                eligible.update([w["object"],dest])
                for k in watch.NAMES[8:]:
                    self.assertEqual(evidence.related("offset",k,dict(object=w["object"],stage=w["id"])),k==dest)
            self.assertEqual({k[:-6] for k in fields if k.endswith("_dx_mm")},eligible)

    def test_v11_is_a_scale_change_without_a_change_of_v10_verdict(self):
        alternative=ROOT/"examples/v10"
        count=0
        for f in alternative.glob("task*/runs/*/measurement.json"):
            old=load(f.with_name("verdict.json"))
            obs=load(f)
            ep=obs["strict"]["episode"]
            case=load(f.parents[2]/"protocol.json")["evidence"][str(ep)]["case"]
            new=metric.evaluate(obs,case)
            for key in ("score","uncapped_score","legacy_score","v2_score"):
                self.assertAlmostEqual(new[key],old[key]/100,places=11)
                self.assertTrue(0<=new[key]<=1)
            self.assertEqual(old["accepted"],new["accepted"])
            self.assertEqual(old["failed"],new["failed"])
            count+=1
        self.assertEqual(count,13)

    def test_fresh_archives_and_negative_controls(self):
        n=0
        for d in sorted((ROOT/'examples/v11').glob('task*')):
            p=load(d/'protocol.json')
            a=driver.Run(d,p,archive=True).run()
            r=a["rows"][0]
            proof=r['verdict']['strict']
            self.assertEqual(proof["max_grip_error"],0)
            self.assertEqual(proof["max_joint_error_rad"],0)
            self.assertEqual(proof["hold_frames"],0)
            self.assertTrue(r['verdict']['strict_verified'])
            self.assertEqual(r["environment"],load(d/'runs'/r['id']/'environment.json'))
            self.assertLessEqual(r["verdict"]["score"],.90)
            self.assertEqual(r['verdict']["accepted"],a['task']==17)
            obs=load(d/'runs'/r['id']/'measurement.json')
            case=p['evidence'][str(r['episode'])]['case']
            if a["task"]==17:
                n+=1
                self.assertEqual(obs["data"]["values"]["sequence"],obs["spec"]["instruction_sequence"])
                self.assertTrue(obs["data"]["values"]["reset_after_each"])
                self.assertLessEqual(max(obs["data"]["diagnostics"]["peak_stroke_mm"]),5.5)
                bad=deepcopy(obs)
                bad["data"]["values"]["press_1_triggers"]=[]
                self.assertFalse(metric.evaluate(bad,case)["accepted"])
            obs["strict"]["max_grip_error"]=1.e-10
            self.assertEqual(metric.evaluate(obs,case)["score"],0.)
        self.assertGreaterEqual(n,2)

    def test_cli_expert_receipts(self):
        for d in sorted((ROOT/'examples/v11').glob('agent*')):
            p=load(d/'protocol.json')
            r=driver.Run(d,p,archive=True).run()
            self.assertEqual(len(r["calls"]),2)
            self.assertEqual(r["roles"],{"expert-1":p["calibration"]})
            self.assertEqual(r["tests"],[])
            self.assertTrue(any(t["split"]=="geometry" for t in r["rows"]))
            folder=d/'agents/expert-1/r1'
            q,a=load(folder/'input.json'),load(folder/'answer.json')
            self.assertIn('table_mm',q['priors']['parameters'])
            self.assertEqual(set(q["geometry"]),set(map(str,p["calibration"])))
            agent.vet(q,a)
            a["parameters"]["left_dx_mm"]["window"]="E999.1"
            with self.assertRaises(ValueError):agent.vet(q,a)

if __name__=='__main__':unittest.main()
