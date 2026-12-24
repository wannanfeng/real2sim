from unittest import TestCase
from unittest.mock import Mock,patch
from contextlib import redirect_stdout
from io import StringIO
import json
import numpy as np
from v16.admission import entry,manager
from v16.admission.bounds import missing
from v16.admission.chain import incident,upstream

class Tabletop(TestCase):
    def test_a_free_strap_can_overhang(self):
        x=np.zeros((8,3,7));x[:,:,6]=1.
        x[1:,1,2]=-.080
        obj={'asset':{0:.04,1:.03}}
        self.assertEqual(missing(x,-.02,obj),[])
        x[6:,0,2]=-.07
        self.assertEqual(missing(x,-.02,obj)[0]['frame'],6)

    def test_malformed_envelope(self):
        x=np.zeros((8,3,7))
        with self.assertRaises(ValueError):missing(x,.05,{'item':{0:-1.}})
        with self.assertRaises(ValueError):missing(x,.05,{'item':{4:.1}})
        x[0,0,0]=np.nan
        with self.assertRaises(ValueError):missing(x,.05,{'item':{0:.1}})

    def test_missing_object_dominates_a_good_grip(self):
        s=dict(windows=[dict(name='task',regular=1.,finer=1.)])
        self.assertTrue(manager.problems(s,{},dict(eligible=False)))
        self.assertFalse(manager.problems(s,{},dict(eligible=True)))

    def test_preserve_only_supported_clocks_without_dropping_the_full_audit(self):
        s=dict(windows=[dict(name='lift',regular=1.,finer=0.)])
        self.assertTrue(manager.problems(s,{'lift':['regular','finer']},dict(eligible=True)))
        self.assertFalse(manager.problems(s,{'lift':['regular']},dict(eligible=True)))

    def test_transitive_impacts_at_two_rates(self):
        for rate in [1,16]:
            p=np.zeros((20,5,2))
            p[4:,2,0]=16.;p[7:,4,1]=6.
            hits=np.zeros((19*rate+1,7,7))
            hits[4*rate,2,0]=.23
            hits[7*rate,4,3]=.18
            items={'upstream':[0],'middle':[2,3],'last':[4]}
            rows=incident(p,hits,items,{'middle':10,'last':16},rate,3.)
            self.assertEqual(rows[1]['path'],['upstream','middle','last'])
            self.assertEqual(rows[0]['contacts'][0]['first_frame'],4.)
            self.assertEqual(upstream([2,0,1],list(items),rows),[0,2,1])

    def test_simultaneous_motion_never_infers_a_transitive_order(self):
        p=np.zeros((20,3,2))
        p[7:,1:,0]=10.
        hits=np.zeros((20,5,5))
        hits[6,1,0]=.1;hits[7,2,1]=.08
        items={'a':[0],'b':[1],'c':[2]}
        rows=incident(p,hits,items,{'b':9,'c':11},1,3.)
        self.assertEqual(rows[-1]['path'],['b','c'])

    def test_observed_robot_contact_never_becomes_an_asset_reset(self):
        p=np.zeros((12,3,2));p[3:,0,0]=4.;p[7:,1,1]=19.
        hits=np.zeros((12,5,5));hits[3,0,4]=.3
        rows=incident(p,hits,{'moved':[0],'late':[1]},{'moved':7,'late':3},1,3.)
        self.assertEqual(len(rows),1)
        self.assertEqual(rows[0]['path'],['moved'])
        self.assertEqual(upstream([1,0],['moved','late'],rows),[1,0])

    def test_local_fallback_preserves_material_support_and_unrelated_objects(self):
        guard=Mock(task=999,ep=999,nominal=[],base=None)
        guard.orig=dict(layout=[[4.,5.,6.,7.],[10.,20.,3.,0.]],table_mm=0.,model={'mass':.1},evidence='Unchanged')
        guard.read.return_value=[]
        record={'targets':[1,0],'fields':{'1':{'heights':{'0.0':{'candidates':[{'line':[12.,16.,6.,87.]}]}}}}}
        with patch.object(manager.environment,'validate'):
            a,b=manager.local_options(guard,record,2)
        self.assertEqual(a['environment']['layout'][1],[12.,16.,3.,0.])
        self.assertEqual(b['environment']['layout'][1],[11.,18.,3.,0.])
        self.assertEqual(guard.orig['layout'][1],[10.,20.,3.,0.])
        self.assertEqual(b['environment']['layout'][0],guard.orig['layout'][0])
        self.assertEqual(a['environment']['model'],guard.orig['model'])
        self.assertEqual(a['environment']['table_mm'],guard.orig['table_mm'])

    def test_default_and_explicit_routes(self):
        for args,n,v in [([],1,'EvidenceReplay-16.1'),(['--v16-0'],1,'EvidenceReplay-16.0'),
                         (['--v15-2'],1,'EvidenceReplay-15.2'),(['--shots','3'],4,None)]:
            output=StringIO()
            with redirect_stdout(output):entry.dispatch(['plan','--task','17',*args])
            record=json.loads(output.getvalue())
            self.assertEqual(len(record['roles']),n)
            if v:self.assertEqual(record['policy']['version'],v)
