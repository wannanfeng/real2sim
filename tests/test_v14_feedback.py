"""Regression cases from independent calibration runs, with no stored fit or test actions."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch
from copy import deepcopy
import numpy as np
from experiments.io import load,write,sha,ROOT
from v11 import press,strict
from v12.asset_geometry import _raster,GRID,bounds
from v14 import feedback,geometry,construction,cooking,registration,cli,pressure
from v13 import calibration

class RepairTests(TestCase):
    def test_contact_windows_can_disagree_with_local_response(self):
        event=dict(object='button',stage='a',status='pass',phases=[])
        report=dict(gates={k:dict(rows=[]) for k in ('inventory','initial','settled','collision','tracking')})
        graph={'events':[event,dict(event,stage='b')]}
        v={'failed':['contact/b'],'inspection':{'numerical':'pass'}}
        f=feedback.classify(report,graph,v)
        self.assertEqual(f['counts'],{'contact_interval':1})
        self.assertEqual(f['failures'][0]['predecessor'],'a')

    def test_failed_geometry_cannot_identify_coefficients(self):
        report=dict(gates={k:dict(rows=[]) for k in ('inventory','initial','settled','collision','tracking')})
        report['gates']['collision']['rows']=[dict(object='left_finger_0',status='fail',reason='cooked_support')]
        v={'failed':[],'inspection':{'numerical':'pass'}}
        r=dict(review=report,graph={'events':[]},row=dict(verdict=v))
        options=[dict(operator=k,affected=['station']) for k in ('dynamics','flex_structure','geometry','solver')]
        from collections import Counter
        _,menu=feedback.menu(r,options,Counter())
        self.assertEqual([o['operator'] for o in menu],['geometry','solver'])

    def test_provenance_and_training_only(self):
        with TemporaryDirectory() as d:
            root=Path(d)
            write(root/'summary.json',dict(task=17,rows=[dict(split='test',operator='baseline',episode=0)]))
            self.assertEqual(feedback.history([root])['cases'],{})
            root=root/'changed'
            write(root/'summary.json',dict(task=17,rows=[dict(split='calibration',operator='baseline',episode=0,id='x',
                                                         proofs={'quality.json':'unbound'})]))
            write(root/'reviews/x/quality.json',{})
            with self.assertRaises(ValueError):feedback.history([root])

    def test_illegal_constructor_and_robot_updates(self):
        for extra in ({'motion':'change'},{'solver':{'iteration_factor':9}},{'build':{'scale':1.12}}):
            with self.assertRaises(ValueError):construction.validate(17,dict(construction.DEFAULT,**extra))

    @skipUnless((ROOT / "assets/se3labs").is_dir(), "Requires separately obtained source assets")
    def test_shell_does_not_fill_recess(self):
        from scipy.spatial import ConvexHull
        for k,p in [(0,[0,0,16]),(3,[0,0,29])]:
            for vertices,faces in geometry.parts(k):
                eq=ConvexHull(vertices.astype(float)*1000.).equations
                self.assertGreater((eq[:,:3]@p+eq[:,3]).max(),0.)
                self.assertEqual(faces.size%3,0)

    @skipUnless((ROOT / "assets/i2rt").is_dir(), "Requires separately obtained source assets")
    def test_measured_surface_detects_spurious_offset(self):
        from v12.asset_sources import _yam
        import base64,zlib
        name,tri,_=next(iter(_yam(ROOT)))
        box=bounds(tri.reshape(-1,3))
        rays=np.array([_raster(tri,i,box,GRID) for i in range(3)])
        def check(a):
            record=dict(n=GRID,hits=int(np.isfinite(a).sum()),data=base64.b64encode(zlib.compress(a.astype('<f4').tobytes())))
            return cooking.audit_rays(tri,record,0)[2]
        self.assertFalse(check(rays))
        rays[0,1]+=1.
        self.assertIn('active pad',check(rays))

    @skipUnless((ROOT / "assets/i2rt").is_dir(), "Requires separately obtained source assets")
    def test_no_edge_no_calibration_adjustment(self):
        from v12.pose_sources import cameras
        cam=cameras(17,159)['wrist_left']
        with self.assertRaises(ValueError):registration.align(cam,cam,np.zeros((360,640,3)),1.)

    def test_unaltered_multi_dispatch(self):
        args=['run','--task','17','--shots','3','--backend','codex']
        with patch.object(cli.cli,'dispatch',return_value=5) as f:
            self.assertEqual(cli.dispatch(args),5)
            f.assert_called_once_with(args)

    def test_single_cli_uses_no_preset(self):
        with patch.object(cli.cli,'dispatch',side_effect=lambda x:x):
            args=cli.dispatch(['repair','--task','17','--episode','159'])
            self.assertIn('--nominal',args)
            self.assertIn('python',args)
            self.assertNotIn('--shots',args)

class SingleOwnerTests(TestCase):
    def test_default_owner_and_retained_panel(self):
        import io,json
        from contextlib import redirect_stdout
        from v14.loop.entry import dispatch
        for args,names in [([],['expert-1']),(['--shots','3'],['expert-1','expert-2','expert-3','master-3'])]:
            text=io.StringIO()
            with redirect_stdout(text):self.assertEqual(dispatch(['plan','--task','17',*args]),0)
            result=json.loads(text.getvalue())
            self.assertEqual(list(result['roles']),names)
            if not args:self.assertEqual(len(result['panels']['1']),9)

    def test_only_persistent_drift_gets_an_expanded_domain(self):
        from v14.loop.entry import Manager
        from v14.manager import Manager as Base
        from unittest.mock import Mock
        m=object.__new__(Manager)
        m.p={'budget':2,'evidence':{'7':{'case':{'fixed':{'button_ids':['A','B']}}}}}
        m.lab=Mock()
        rows=[dict(drift_mm=[0.,4.],loss=1.),dict(drift_mm=[5.,5.],loss=3.)]
        safe=dict(drift_mm=[.1,.2],loss=1.05)
        m.screen=Mock(return_value=[safe])
        with patch.object(Base,'search',return_value=rows),patch('v14.loop.stability.explore',return_value=[{}]) as expand,patch('v14.loop.stability.pool',return_value=[]):
            self.assertIs(m.search('expert-1',7,{})[0],safe)
            self.assertEqual(m.lab.record.call_args.args[1]['persistent'],['B'])
            self.assertEqual(expand.call_count,1)
            m.search('expert-1',7,{})
            self.assertEqual(expand.call_count,1)

    def test_mixed_material_hypotheses_do_not_pool(self):
        from v14.loop.stability import pool
        with self.assertRaisesRegex(ValueError,'Mixed material'):
            pool(0,dict(calibration={}),[dict(environment={'model':{'base_mu':x}}) for x in (.8,.9)])

    def test_expanded_and_pooled_heights_are_json_scalars(self):
        from v14.loop import stability
        from v11 import environment
        from contextlib import ExitStack
        base=np.asarray(environment.baseline(17,159))
        g=np.array([[0.,0.],[-2.,-2.],[0.,2.],[2.,0.]])
        fixed=press.case(159)['fixed']
        rec={'environment':dict(layout=base.tolist(),table_mm=6.,evidence='Fixture from the registered layout.',model={}),
             'drift_mm':[.2,6.,.3],'windows':[dict(peak=3.,k=0)]}
        with ExitStack() as scope:
            for who,key,ret in [(stability,'scan',({'fixed':fixed},base,g,None)),
                    (calibration,'_resolve',({},[],None)),(calibration,'sources',(None,[])),
                    (calibration,'evaluate',dict(status='pass')),(stability.pose,'_plane',dict(status='pass')),
                    (stability.support_search,'_feasible',np.ones(len(g),bool))]:
                scope.enter_context(patch.object(who,key,return_value=ret))
            for method in (stability.explore,stability.pool):
                candidates=method(159,{'calibration':{}},[rec])
                self.assertTrue(candidates)
                for c in candidates:
                    self.assertIs(type(c['table_mm']),float)
                    environment.validate(17,159,c)
