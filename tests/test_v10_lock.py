"""Independent anti-edit tests for strict follower replay."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from experiments.io import ROOT,load
from v10 import driver, strict, materials, priors, press
from v10.cli import dispatch


class Lock(unittest.TestCase):
    def setUp(self):
        self.q=np.zeros((5,14))
        self.q[1:,1]=[1.2,-.33,1.8,.01]
        self.q[:,6]=[0.,1.,0.,.27,1.]

    def test_fast_moves_and_grip_are_not_clipped(self):
        for n in (8,16):
            x=strict.interpolate(self.q,n)
            self.assertEqual(x.shape,(4*n+1,14))
            np.testing.assert_array_equal(x[::n],self.q)
            np.testing.assert_allclose(x[1],self.q[1]/n)
            np.testing.assert_allclose(x[n+n//2],(self.q[1]+self.q[2])/2)

    def test_one_ulp_and_extra_frames_rejected(self):
        u=self.q[1:]
        strict.check_commands(self.q,self.q[0],u)
        for col in range(14):
            v=u.copy()
            v[2,col]=np.nextafter(v[2,col],np.inf)
            with self.assertRaises(ValueError):strict.check_commands(self.q,self.q[0],v)
        for v in (u[:-1],u[::-1],np.vstack([u,u[-1]])):
            with self.assertRaises(ValueError):strict.check_commands(self.q,self.q[0],v)

    def test_unsynchronized_source(self):
        with TemporaryDirectory() as tmp:
            p=Path(tmp)/'follower.npz'
            for t in (np.arange(5)/31,np.array([0,1,1,3,4])/30):
                np.savez(p,q=self.q,t=t)
                with self.assertRaises(ValueError):strict.source(p)
            np.savez(p,q=self.q,t=np.arange(5)/30)
            np.testing.assert_array_equal(strict.source(p),self.q)

    def test_pad_displacement_between_identical_frame_samples(self):
        a=np.zeros((33,4,7));a[...,6]=1.
        for col in (0,3):
            b=a.copy()
            b[5,2,col]=.001
            with self.assertRaises(ValueError):strict.delta(a,b)
        b=a.copy()
        b[...,6]=-1.
        self.assertEqual(strict.delta(a,b),(0.,0.))

    def test_fixed_scope_has_no_model_calls(self):
        p=driver.schedule(17,[],[164])
        self.assertEqual((p["roles"],p["tests"],p["fixed_episodes"]),({},[],[164]))
        for bad in ([164,164],[487],[]):
            with self.assertRaises(ValueError):driver.schedule(17,[],bad)
        with self.assertRaises(ValueError):driver.schedule(5,[1],[99])
        self.assertEqual(len(driver.schedule(17,[1,2,3])["roles"]),5)
        self.assertEqual(len(driver.schedule(39,[1])["roles"]),1)

    def test_physical_label_provenance(self):
        c=press.case(164)
        p=priors.catalogue(c)
        labels=[dict(id=k,target=v["default"],unit=v["unit"],tol=.01,
                     source="Independent test fixture",verified=True,independent=True)
                for k,v in p["parameters"].items()]
        self.assertEqual(materials.references(labels,p),labels)
        for incomplete in (labels[1:],labels+[labels[0]]):
            with self.assertRaises(ValueError):materials.references(incomplete,p)
        for k,v in [('verified',False),('independent',False),('source',''),('unit','kg invalid'),('tol',0)]:
            with self.assertRaises(ValueError):materials.references([dict(labels[0],**{k:v}),*labels[1:]],p)

    def test_compact_v10_when_present(self):
        from v10.cli import verify
        bundle=ROOT/'examples/v10'
        if not (bundle/'task5/summary.json').exists():
            self.skipTest('Compact run not installed')
        for task in (17,39,5):
            rows=verify(bundle/f'task{task}',archive=True)['rows']
            for row in rows:
                v=row['verdict']
                self.assertTrue(v['strict_verified'])
                self.assertEqual(v['strict']['max_grip_error'],0)
                self.assertEqual(v['strict']['max_joint_error_rad'],0)
                self.assertEqual(v['strict']['hold_frames'],0)
                self.assertEqual(v['physical_validation']['status'],'unverified')
                self.assertLessEqual(v['score'],90)
                self.assertEqual(set(v['physical_readback']),set(row['model']))


if __name__=='__main__':
    unittest.main()
