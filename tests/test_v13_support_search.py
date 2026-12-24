"""Safety and source-restriction controls for the initial reach search."""
from unittest import TestCase,main
from unittest.mock import patch
from copy import deepcopy
import numpy as np

from v13 import support_search as s,manager,lab
from v11 import environment,priors
from v11.worker import adapter


def recorded(ep,level):
    return {"row":{"episode":ep,"split":"calibration"},"review":{"gates":{
        "interaction":{"status":"fail","rows":[{"metrics":{"peak_travel_mm":level}} for _ in range(4)]}}}}


class SupportTests(TestCase):
    def test_cross_scope_is_rejected(self):
        r=recorded(159,0.)
        with self.assertRaises(ValueError):s.propose(17,[161],{},[r])
        r["row"]["split"]="test"
        with self.assertRaises(ValueError):s.propose(17,[159],{},[r])

    def test_keep_existing_contacts(self):
        with patch.object(s,"_sweeps",side_effect=AssertionError("Unexpected search")):
            self.assertIsNone(s.propose(17,[159],{},[recorded(159,4.)]))
            r=recorded(159,0.)
            r["review"]["gates"]["interaction"]["status"]="unknown"
            self.assertIsNone(s.propose(17,[159],{},[r]))
            self.assertIsNone(s.propose(39,[487],{},[recorded(487,0.)]))

    def test_one_world_multiple_views_with_read_only_coefficients(self):
        eps=[161,159,173]
        envs={ep:lab.reset(17,ep,{"fixed":12.}) for ep in eps}
        shared={"validated":True,"episodes":eps}
        configs={ep:lab.configuration(env,shared) for ep,env in envs.items()}
        preserved=deepcopy(configs)
        def grid(ep):
            g=np.zeros((3,3,2))+50
            g[:,0]=4.
            g[:,0,1]=10.
            return dict(fixed=dict(threshold_mm=2.7,stroke_mm=5.5,release_mm=1.)),np.array(envs[ep]["layout"]),np.array([[0,0],[1,1]]),g,np.arange(3)
        with (patch.object(s,"_sweeps",side_effect=grid),
              patch.object(s,"_feasible",return_value=np.array([True,True])),
              patch.object(s.calibration,"_resolve",return_value=({}, {}, None)),
              patch.object(s.calibration,"sources",return_value=(None,{})),
              patch.object(s.calibration,"evaluate",return_value=dict(status="pass",registration_applied=True)),
              patch.object(s.pose,"_plane",return_value=dict(status="pass"))):
            out,proof=s.propose(17,eps,configs,[recorded(e,0) for e in eps])
        self.assertEqual(configs,preserved)
        self.assertTrue(6.7<=proof["height_mm"]<=9.5)
        rule=manager.freeze_rule(17,eps[0],out[eps[0]])
        for ep in eps:
            self.assertEqual(out[ep]["environment"]["model"],{"fixed":12.})
            self.assertTrue(manager.identical(manager.transfer(17,ep,rule),out[ep]))

    def test_backtracking_preserves_static_physics(self):
        env=lab.reset(17,159,{"fixed": 5.5})
        old={159:lab.configuration(env)}
        new=deepcopy(old)
        new[159]["environment"]["table_mm"]=8.
        new[159]["environment"]["layout"][1][0]+=1.
        candidate=manager.retreat(old,new,.8)[159]
        self.assertEqual(candidate["environment"]["table_mm"],6.4)
        self.assertEqual(candidate["environment"]["layout"],new[159]["environment"]["layout"])
        self.assertEqual(manager.world(candidate),manager.world(old[159]))
        with self.assertRaises(ValueError):manager.retreat(old,new,.25)
        new[159]["environment"]["model"]["fixed"]=999.
        with self.assertRaises(ValueError):manager.retreat(old,new,.8)

    def test_repair_ledger_includes_every_decision(self):
        values=dict(operator="support_search",reason="contact absent",promoted=False,before=[1],after=[0],regressions=["a"])
        summary=manager.summarize_history(values)
        self.assertEqual(set(summary),{"operator","reason","promoted","before","after"})
        self.assertFalse(summary["promoted"])


if __name__=="__main__":main()
