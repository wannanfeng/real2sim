"""Regression controls for static registration and optional archived controllers."""
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from unittest import TestCase
from unittest.mock import patch
import numpy as np
from v15.guarded import registration as g,entry
from v15.guarded.manager import localized

def mark(name='prop',status='pass',fields=('wrist_px','feature_px')):
    return dict(object=name,status=status,metrics={'limits':dict.fromkeys(fields,6.)})

class GuardedReset(TestCase):
    def test_missing_evidence_and_regressions(self):
        for a,b in [('pass','fail'),('pass','unknown'),('unknown','fail')]:
            self.assertTrue(g.losses([mark(status=a)],[mark(status=b)]))
        for a,b in [('unknown','unknown'),('unknown','pass'),('fail','pass')]:
            self.assertFalse(g.losses([mark(status=a)],[mark(status=b)]))
        self.assertTrue(g.losses([mark()],[mark(fields=('feature_px',))]))
        with self.assertRaises(ValueError):g.losses([mark()],[mark('other')])
        with self.assertRaises(ValueError):g.losses([mark()],[])

    def test_overhead_fit_is_independent_of_wrist_error(self):
        sample=dict(overhead_px=1.,feature_px=4.,yaw_error_deg=2.)
        self.assertEqual(g.margin({**sample,'wrist_px':50.}),g.margin(sample))
        self.assertEqual(g.margin({} ),float('inf'))
        self.assertEqual(g.margin({'feature_px':np.nan}),float('inf'))

    def test_height_and_wrapped_yaw(self):
        a=[0.,10.,4.,178.]
        b=[6.,14.,4.,-178.]
        self.assertEqual(g.blend(a,b,.5),[3.,12.,4.,180.])
        with self.assertRaises(ValueError):g.blend(a,b[:2]+[6.,1.],.2)
        with self.assertRaises(ValueError):g.blend(a,b,1.1)

    def test_preserve_unrelated_coordinates_and_physics(self):
        c=dict(environment=dict(layout=[[0,0,0,0],[11,1,1,1],[22,2,2,2]],model={'mass':.5},table_mm=4.))
        altered=deepcopy(c)
        altered['environment'].update(layout=[[1,0,0,0],[15,1,1,1],[23,2,2,2]],table_mm=9.,model={'mass':1.})
        options=localized(c,[altered],[2,0])
        self.assertEqual(len(options),2)
        for j,o in zip((2,0),options,strict=True):
            e=o['environment']
            self.assertEqual(e['table_mm'],4.)
            self.assertEqual(e['model'],{'mass':.5})
            self.assertEqual(o['scale'],0.)
            self.assertEqual([i for i,v in enumerate(e['layout']) if v!=c['environment']['layout'][i]],[j])
        self.assertEqual(c['environment']['layout'][0],[0,0,0,0])

    def test_duplicate_rejection_is_not_candidate_acceptance(self):
        guard=object.__new__(g.Guard)
        guard.history=set()
        guard.nominal=[mark()]
        option=dict(environment=dict(layout=[[3,2,1,0]],model={},table_mm=1.),scale=0.)
        with patch.object(guard,'read',return_value=[mark()]),patch.object(guard,'project',return_value=(option,[],[])):
            kept,r=guard.screen([option,option])
            self.assertEqual(len(kept),1)
            self.assertEqual(r[1]['rejected'],['duplicate'])
            self.assertFalse(guard.screen([option])[0])
            with self.assertRaises(ValueError):guard.screen([],19)

    def test_historical_and_panel_routes(self):
        for extra,n,version in [([],1,entry.VERSION),(['--shots','1'],1,entry.VERSION),
                               (['--v15-0'],1,'EvidenceReplay-15.0'),(['--shots','3'],4,None)]:
            out=StringIO()
            with redirect_stdout(out):entry.dispatch(['plan','--task','17',*extra])
            protocol=json.loads(out.getvalue())
            self.assertEqual(len(protocol['roles']),n)
            if version:self.assertEqual(protocol['policy']['version'],version)

    def test_test_mode_reuse_forbidden(self):
        for action in ['replay','run']:
            with self.assertRaises(ValueError):entry.dispatch([action,'--reuse-physics','invalid'])

    def test_projection_and_wrist_veto_on_the_same_static_hypothesis(self):
        guard=object.__new__(g.Guard)
        guard.task,guard.ep=101,202
        guard.orig=dict(layout=[[0,0,0,0]],table_mm=0.,model={},evidence='Registered source')
        guard.anchors={0.:[[0,0,0,0]]}
        guard.base=guard.orig['layout']
        guard.levels={}
        guard.marks=[dict(name='prop',uv=[10.,25.],missing='No asymmetric feature')]
        guard.nominal=[mark()]
        proposal=dict(environment=dict(guard.orig,layout=[[20.,0.,0.,42.]]),scale=0.)
        with patch.object(g.environment,'validate'),patch.object(g.pose,'_plane',return_value={'status':'pass'}),\
                patch.object(guard,'overhead',side_effect=lambda i,a,h:a[0]/10.),\
                patch.object(guard,'read',side_effect=[[mark()],[mark(status='fail')]]):
            accepted,repair,rejected=guard.project(proposal)
            rejected_pose,_,veto=guard.project(proposal)
            self.assertFalse(rejected)
            self.assertTrue(repair)
            self.assertTrue(veto)
            self.assertEqual(accepted,rejected_pose)
            self.assertLess(accepted['environment']['layout'][0][0],10.)
            self.assertEqual(accepted['environment']['layout'][0][3],0.)
            self.assertEqual(proposal['environment']['layout'][0],[20.,0.,0.,42.])
