"""Negative controls for post-settling calibration with asymmetric fields."""
from copy import deepcopy
from io import StringIO
from contextlib import redirect_stdout
import json
from unittest import TestCase
from unittest.mock import Mock
from v15.settle import entry
from v15.settle.manager import recover_bank
from v15.settle.operator import compensate

def row(label,status='pass',settled=False):
    limits=dict(overhead_px=4.,overhead_xy_mm=12.)
    if settled:limits.update(settle_xy_mm=3.,settle_z_mm=3.)
    return dict(object=label,status=status,metrics=dict(limits=limits,overhead_px=2.,
         overhead_xy_mm=2.,residual_xy_mm=[0.,2.]))

class MeasuredRecovery(TestCase):
    def setUp(self):
        self.names=['mobile','other']
        self.raw=[row(x) for x in self.names]
        self.rest=[row(x,settled=True) for x in self.names]
        self.before={'initial':{'rows':deepcopy(self.raw)},'settled':{'rows':deepcopy(self.rest)}}
        self.rest[0]['status']='fail'
        self.rest[0]['metrics'].update(overhead_px=5.,overhead_xy_mm=15.,residual_xy_mm=[-12.,9.])
        self.env=dict(layout=[[320.,220.,7.,23.],[110.,100.,5.,0.]],table_mm=-.5,
                      model={'mass':.1},evidence='Registered reset and physical prior.')

    def test_distinct_initial_and_settled_witnesses(self):
        before=deepcopy(self.env)
        result,edits=compensate(self.before,self.raw,self.rest,self.env)
        self.assertEqual(before,self.env)
        self.assertEqual(len(edits),1)
        self.assertEqual(result['layout'][0],[323.75,217.1875,7.,23.])
        self.assertEqual(result['layout'][1],self.env['layout'][1])
        for k in ('model','table_mm'):self.assertEqual(result[k],self.env[k])

    def test_no_script_and_no_identifiers_in_geometry(self):
        for source in (self.raw,self.rest,self.before['initial']['rows'],self.before['settled']['rows']):
            for i,a in enumerate(source):a['object']=f'arbitrary-{i}'
        self.before['settled']['rows'][0]['status']='unknown'
        result,edits=compensate(self.before,self.raw,self.rest,self.env)
        self.assertEqual(result.keys(),self.env.keys())
        self.assertEqual(edits[0]['object'],'arbitrary-0')

    def test_evidence_loss_before_settling_cannot_use_retry(self):
        self.raw[1]['status']='unknown'
        self.assertEqual(compensate(self.before,self.raw,self.rest,self.env),(None,[]))

    def test_wrist_only_residual_and_passing_objects_are_ignored(self):
        z=self.rest[0]
        z['metrics'].update(overhead_xy_mm=2.,overhead_px=2.,wrist_px=24.)
        self.assertEqual(compensate(self.before,self.raw,self.rest,self.env),(None,[]))
        self.assertEqual(compensate(self.before,self.raw,self.before['settled']['rows'],self.env),(None,[]))

    def test_corrupt_and_out_of_range_observations(self):
        self.rest[0]['metrics']['residual_xy_mm'][0]=-10.
        with self.assertRaises(ValueError):compensate(self.before,self.raw,self.rest,self.env)
        for residual in ([float('nan'),2.],[55.,0.],[]):
            self.rest[0]['metrics'].update(residual_xy_mm=residual,overhead_xy_mm=55.)
            self.assertIsNone(compensate(self.before,self.raw,self.rest,self.env)[0])

    def test_screen_import_respects_test_lock(self):
        controller=Mock(live=True,lock='sealed',reuse='old')
        with self.assertRaises(ValueError):recover_bank(Mock(lab=controller),'owner','source',123,[])

    def test_older_and_default_plans(self):
        for k,expected in [([],entry.VERSION),(['--v15-1'],'EvidenceReplay-15.1'),(['--v15-0'],'EvidenceReplay-15.0')]:
            out=StringIO()
            with redirect_stdout(out):entry.dispatch(['plan','--task','17',*k])
            self.assertEqual(json.loads(out.getvalue())['policy']['version'],expected)

class ConvergenceTiming(TestCase):
    def test_an_offset_on_a_secondary_link_counts_and_quaternion_sign_does_not(self):
        from tools.v15_divergence import residuals
        from v13.solver import LIMITS
        import numpy as np
        old=np.zeros((8,4,7))
        old[:,:,6]=1.
        new=old.copy()
        new[:,:,6]=-1.
        new[1,0,0]=1.
        new[4,3,1]=.020
        mm,ang,first=residuals(old,new,[1,3],LIMITS)
        self.assertEqual(first,4)
        self.assertAlmostEqual(mm.max(),20.)
        self.assertEqual(ang.max(),0.)

    def test_mismatched_clocks_and_nonfinite_data_fail(self):
        from tools.v15_divergence import residuals
        from v13.solver import LIMITS
        import numpy as np
        a=np.zeros((2,2,7))
        a[:,:,6]=1.
        with self.assertRaises(ValueError):residuals(a,a[:1],[1],LIMITS)
        a[0,1,1]=np.nan
        with self.assertRaises(ValueError):residuals(a,a,[1],LIMITS)
