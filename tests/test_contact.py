"""Regression tests independent of Isaac and cloud services."""
import unittest
from pathlib import Path
import json
import numpy as np

from experiments.priors import propose, pair_mu
from experiments.protocols import press
from experiments.watch import other_grasps, longest_off, grasp
from experiments.surface import Surface, section_error
from experiments.cooked import Hull, signed_separation_mm
from experiments.io import EXAMPLES, load, sha


class GeometryTests(unittest.TestCase):
    def test_triangle_edges_and_degenerate_faces(self):
        s=Surface([[[0,0,0],[1,0,0],[0,1,0]],[[2,0,0]]*3])
        np.testing.assert_allclose(s.distance([[.2,.3,1.4],[.5,.5,0],[2,0,.3]]),[1.4,0,.3])

    def test_inner_hole_with_equal_extents(self):
        xs=np.linspace(-1,1,11)
        xx,zz=np.meshgrid(xs,xs)
        def slab(y):
            return [[[x0, y0, -1],[x1, y1, -1],[x0,y0,1]]
                    for x0,x1,y0,y1 in [(-1,0,0,y),(0,1,y,0)]]+[
                   [[x1,y1,-1],[x1,y1,1],[x0,y0,1]]
                    for x0,x1,y0,y1 in [(-1,0,0,y),(0,1,y,0)]]
        back=np.asarray(slab(0))+[0,5,0]
        real=np.vstack([slab(3),back])
        proxy=np.vstack([slab(0),back])
        np.testing.assert_equal(np.ptp(real.reshape(-1,3),axis=0),np.ptp(proxy.reshape(-1,3),axis=0))
        r=section_error(real,proxy,xx,zz)
        self.assertGreater(r["negative_y"]["excess_p95_mm"],2.)
        self.assertAlmostEqual(r["positive_y"]["excess_p95_mm"],0.)

    def test_separating_axis_vs_witness(self):
        import itertools
        h=Hull(list(itertools.product([-1.,1.],repeat=3)))
        poses=np.array([[0,0,0,0,0,0,1],[.00213,0,0,0,0,0,1.]])
        self.assertAlmostEqual(signed_separation_mm(h,h,poses),.13)
        self.assertAlmostEqual(h.surface.distance([[1.,4.8,0]])[0],3.8)
        poses[1,0]=.0019
        self.assertAlmostEqual(signed_separation_mm(h,h,poses),-.1)

    def test_wrong_object_even_when_target_eventually_arrives(self):
        c=np.array([[step,pad,6] for step in range(24) for pad in [13,14]])
        found=other_grasps(c,1,3,13,7)
        self.assertEqual(found["6"]["longest_ms"],100.)
        self.assertFalse(other_grasps(c,1,3,13,6))

    def test_continuity(self):
        self.assertAlmostEqual(longest_off(np.array([1,0,0,0,1,0],bool)),12.5)
        self.assertEqual(longest_off(np.ones(8,bool)),0.)

    def test_opposition_and_normal(self):
        e=dict(id="pick",start=1,end=6,object=0,side=0,expected_part="body",carry=[1,3],
               close=[1,1],release=[4,4],outcome="transport")
        p=np.zeros((49,39,7))
        p[:,11,0]=-.01
        p[:,12,0]=.01
        def trial(x,normal):
            c=np.array([[t,pad,0,.1,px,0.,0.,0.,nx,0,0] for t in range(24)
                        for pad,px,nx in [(11,-4,-1),(12,x,normal)]])
            return grasp(e,c,p,None)
        self.assertEqual(trial(4,1)["opposed_fraction"],1.)
        self.assertEqual(trial(-1,1)["opposed_fraction"],0.)
        self.assertEqual(trial(4,-1)["opposed_fraction"],0.)

    def test_assembly_contacts_are_not_a_grasp(self):
        from experiments.watch import members
        self.assertTrue(16 in members(5) and 16 not in members(6))
        p=np.zeros((49,39,7))
        p[:,11,0]=-.01
        p[:,12,0]=.01
        e=dict(id="test",start=1,end=6,object=7,side=0,expected_part="case",
               carry=[1,3],close=[1,1],release=[4,4],outcome="transport")
        c=np.array([[t,pad,part,.1,x,0.,0.,0.,nx,0,0] for t in range(24)
                    for pad,part,x,nx in [(11,31,-4,-1),(12,36,4,1)]])
        r=grasp(e,c,p,None)
        self.assertEqual(r["dual_any_fraction"],1.)
        self.assertEqual(r["dual_part_fraction"],0.)
        self.assertFalse(r["contact"])
        e["expected_part"]="strap"
        self.assertTrue(grasp(e,c,p,None)["contact"])


class PriorAndInputTests(unittest.TestCase):
    def test_sources_override_analogues(self):
        self.assertEqual(propose("analog_watch_total_g",official=80,measured=65)["candidates"],[80])
        self.assertEqual(propose("pad_pair_static_mu",measured=.44)["candidates"],[.44])
        self.assertEqual(propose("pad_pair_static_mu")["candidates"][0],.7)

    def test_calibration_only(self):
        rows=[dict(parameter="pad_pair_static_mu",unit="1",split="calibration",value=x,loss=y)
              for x,y in [(.5,4),(.7,1),(1.,5)]]
        self.assertEqual(propose("pad_pair_static_mu",trials=rows)["search_interval"],[.5,1.])
        rows[-1]["split"]="test"
        with self.assertRaises(ValueError):
            propose("pad_pair_static_mu",trials=rows)

    def test_realized_pair(self):
        a=dict(mode="multiply",static=.62,dynamic=.51)
        b=dict(mode="max",static=1.32,dynamic=1.1)
        self.assertEqual(pair_mu(a,b),b)

    def test_new_packets(self):
        for case in ("17-180","17-197","39-486","39-487"):
            root=EXAMPLES/case
            for key,value in load(root/"inputs.json").items():
                self.assertEqual(sha(root/key),value)

    def test_press_cuts_are_checked(self):
        with self.assertRaises(ValueError):
            press([dict(side=1,button=1,peak_frame=10)],"17-151",100,[11,9])


if __name__=="__main__":
    unittest.main()
