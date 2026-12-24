"""Offline adversarial checks for the v9 study contract."""
from copy import deepcopy
from pathlib import Path
import unittest
from experiments import metric as v1
from experiments.io import ROOT, load
from v9 import metric, priors, driver, evidence, agent, press


def synthetic():
    wins=[dict(id=f's{i}',off_center_mm=14 if i==0 else 1,button=0,peak_frame=i*50) for i in range(10)]
    case=dict(task=17,windows=wins)
    def rule(name):
        return dict(id=name,kind='exact',target=True)
    obs=dict(values={k:True for k in ('asset','safe','goal')},events={},case='a')
    ref=dict(case='a',version=v1.VERSION,weights=v1.DEFAULT,pass_at=80,assets=[rule('asset')],
             protection=[rule('safe')],goal=[rule('goal')],stages=[])
    probes=[]
    for w in wins:
        k=w['id']
        ref['stages'].append(dict(id=k,window=[0,30],tol_frames=3,events=[['left',10]],
                                  source='synthetic',response=[rule('ok_'+k)]))
        obs["values"]['ok_'+k]=True
        obs["events"][k]=[['left',10]]
        probes.append(dict(id='tilt_'+k,stage=k,object='base',kind='abs',value=0.,target=0.,
                           tol=2.,origin='guard',source='fixture',unit='deg',required=True))
    return dict(spec=ref,data=obs,probes=probes),case


class Evaluation(unittest.TestCase):
    def test_equal_error_on_harder_case_costs_more(self):
        a,c=synthetic()
        self.assertAlmostEqual(metric.evaluate(a,c)['score'],100)
        def miss(index):
            b=deepcopy(a)
            b['data']['events']['s'+str(index)]=[]
            return metric.evaluate(b,c)
        h,e=miss(0),miss(1)
        self.assertEqual(e['legacy_score'],h['legacy_score'])
        self.assertLess(h['score'],e['score'])
        self.assertLess(e['score'],e['legacy_score'])
        self.assertFalse(h["accepted"])

    def test_asset_gate_and_missing_channels(self):
        a,c=synthetic()
        a['data']['values']['asset']=False
        self.assertEqual(metric.evaluate(a,c)['score'],0)
        a['data']['values']['asset']=True
        a["probes"][1]["value"]=None
        r=metric.evaluate(a,c)
        self.assertIn('dynamics/tilt_s1',r['missing'])
        self.assertIsNone(metric.rank([r]))
        a["probes"].append(a["probes"][0])
        with self.assertRaises(ValueError):
            metric.evaluate(a,c)

    def test_smooth_residual_at_saturated_v1(self):
        a,c=synthetic()
        r=[]
        for value in (0,1,2,4):
            a['probes'][0]['value']=value
            r.append(metric.evaluate(a,c))
        self.assertEqual({q['legacy_score'] for q in r},{100})
        self.assertTrue(all(r[i]['score']>r[i+1]['score'] for i in range(3)))
        self.assertEqual([x['accepted'] for x in r],[True,True,True,False])
        self.assertEqual(len({q['signature'] for q in r}),1)
        a['probes'][0]['tol']=5
        self.assertNotEqual(metric.signature(a),r[-1]['signature'])

    def test_roles_and_panels(self):
        p=driver.schedule(17,[1,2,3])
        self.assertEqual([len(q) for q in p['panels'].values()],[9,8,7])
        self.assertEqual(p['roles']['master-2'],[161,159])
        for k,episodes in p['panels'].items():
            self.assertFalse(set(p['calibration'][:int(k)]) & set(episodes))
        for t in (17,39,5):
            self.assertEqual(list(driver.schedule(t,[1])['roles']),['expert-1'])
        with self.assertRaises(ValueError):
            driver.schedule(5,[2])

    def test_priority_and_lock(self):
        c=press.case(161)
        info=c['parameters']['cap_mass']
        d=dict(value=info['default'],unit="kg",source="test fixture")
        z={'cap_mass':{'official':d,'measured':dict(d,value=info['lo'])}}
        p=priors.catalogue(c,z)
        self.assertEqual(p['parameters']['cap_mass']['origin'],'official')
        m=priors.default(p)
        self.assertEqual(m['cap_mass'],info['default'])
        priors.validate(p,m)
        for q in (dict(m,cap_mass=m['cap_mass']+.00001),dict(m,hand=1),dict(m,base_mu=float("nan"))):
            with self.assertRaises(ValueError):
                priors.validate(p,q)
        d['unit']='g'
        with self.assertRaises(ValueError):
            priors.catalogue(c,z)

    def test_signal_and_parameter_traceability(self):
        folder=ROOT/'examples/v9/task17'
        if not (folder/'protocol.json').exists():
            self.skipTest('Compact evidence bundle is optional')
        d=folder/'agents/expert-1/r1'
        q,a=load(d/'input.json'),load(d/'answer.json')
        agent.vet(q,a)
        b=deepcopy(a)
        b['parameters']['cap_mass']['window']='E164.other'
        with self.assertRaises(ValueError):agent.vet(q,b)
        b=deepcopy(a)
        del b['channels']['velocity']
        with self.assertRaises(ValueError):agent.vet(q,b)
        c=load(folder/'protocol.json')['evidence']['161']['case']
        raw=load(folder/'evidence/161.json')
        evidence.verify(c,raw)
        raw['records'][0]['status']='missing'
        raw['records'][0]['reason']=''
        with self.assertRaises(ValueError):evidence.verify(c,raw)
        raw['records'].pop()
        with self.assertRaises(ValueError):evidence.verify(c,raw)


if __name__=='__main__':
    unittest.main()
