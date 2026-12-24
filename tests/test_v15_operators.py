"""Negative controls and cross-adapter invariants for source-only repair."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import inspect
import json
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless, SkipTest
from unittest.mock import Mock,patch
import numpy as np

from experiments.io import ROOT,load
from v11 import environment,hang,watch,strict
from v12.asset_geometry import compare
from v15 import adapters,construction,contact_mug,entry,geometry,runner,search,windows,screen


class EvidenceContract(TestCase):
    def test_fixed_motion_and_nominal_aperture(self):
        for task,ep in [(5,99),(17,159),(39,487),(39,486)]:
            with self.subTest(task=task,episode=ep):
                base = hang.HOME if task == 5 else ROOT
                if not (base/"assets/i2rt").is_dir():
                    raise SkipTest("Requires the external robot model")
                # The legacy FK modules have absolute imports. Use a separate
                # process when different station parsers share the test suite.
                import subprocess,sys
                cmd=['from v15 import windows','from v11 import strict',f't,e={task},{ep}',
                     'data=windows.evidence(t,e)','q,frames,travel=windows.measurement(t,e)',
                     'assert frames.shape==(len(q),20,4,4)','assert strict.signature(q)==data["state"]',
                     'assert data["attempts"] and all(a["min_gap_mm"]>=0 for a in data["attempts"])']
                subprocess.run([sys.executable,'-Bc',';'.join(cmd)],check=True,cwd=ROOT)

    def test_first_attempt_cannot_use_later_pose(self):
        with patch.object(windows,'measurement',return_value=(np.zeros((10,14)),np.zeros((10,20,4,4)),.04695)):
            events=[windows.Window('miss',2,0,'case',(1,3),(),(3,4),'miss'),
                    windows.Window('recovery',2,1,'case',(5,7),(7,8),(8,9),'transport')]
            with patch.object(windows,'events',return_value=events):self.assertEqual(windows.first_closures(39,487),{})

    def test_no_test_proposals(self):
        m=object.__new__(runner.Manager)
        m.lab=Mock(lock='frozen')
        m.p={'roles':{'expert-1':[159]},'calibration':[159]}
        with self.assertRaises(ValueError):m.bank(159,'expert-1','test',[{}])
        m.lab.lock=None
        with self.assertRaises(ValueError):m.bank(157,'expert-1','test',[{}])

    def test_recipe_has_no_action_or_individual_body_override(self):
        for t in strict.FINGERS:
            construction.validate(t,construction.DEFAULT)
            for k,v in [('trajectory',[]),('grip_delta',.001),('attach','cup'),('pad_scale',True),('pad_scale',-1),
                        ('pad_scale',1.5),('table_script','x')]:
                with self.assertRaises(ValueError):construction.validate(t,dict(build={**construction.BUILD,k:v},solver={}))

    def test_original_event_and_mechanism_checks(self):
        before=inspect.getsource(hang._readout)
        after=inspect.getsource(contact_mug.readout)
        self.assertEqual(before[before.index('    spec=base('):],after[after.index('    spec=base('):])
        before=inspect.getsource(watch.check_mechanics)
        after=inspect.getsource(adapters.check_mechanics)
        self.assertEqual(before[before.index('    for i in range(15,39)'):],after[after.index('    for i in range(15,39)'):])

    def test_default_and_optional_paths(self):
        for shots,n in [([],1),(['--shots','3'],4)]:
            out=StringIO()
            with redirect_stdout(out):entry.dispatch(['plan','--task','17',*shots])
            p=json.loads(out.getvalue())
            self.assertEqual(len(p['roles']),n)
            if n==1:self.assertEqual(p['policy']['version'],entry.VERSION)

    def test_clock_cannot_substitute_prefix_or_exchange_materials(self):
        q=np.ones((12,14))
        options=[dict(environment={'a':1},scale=0.)]
        record=dict(source=strict.signature(q),last=11,isolated=True,candidates=[{'a':1}],scale=[0.])
        with patch.object(windows,'measurement',return_value=(q,None,None)):
            runner.verify_clock(record,17,159,options,True)
            for edit in ({'source':'other'},{'scale':[1.]},{'last':8},{'isolated':False},{'candidates':[]}):
                with self.assertRaises(ValueError):runner.verify_clock(dict(record,**edit),17,159,options,True)


class SourceSurfaces(TestCase):
    @skipUnless((hang.HOME / "assets/se3labs").is_dir(), "Requires separately obtained source assets")
    def test_source_aperture_and_empty_interior(self):
        from scipy.spatial import ConvexHull
        with hang._modules():
            from common import mesh
            x,t,c,comp=mesh(1)
            tri=x[t[comp[t[:,0]]==0]]
            z=geometry.inner_floor(tri)
            self.assertAlmostEqual(z,2.8,delta=.2)
            parts=[v.astype(float)*1000 for _,v,_ in geometry.mug_parts(1)]
            for v in parts:
                faces=ConvexHull(v).equations
                self.assertGreater((faces[:,:3]@[0.,0.,7.]+faces[:,3]).max(),0.)
            self.assertEqual(compare(x[t],parts,'prop')[1],[])

    def test_ambiguous_non_cavity_is_rejected(self):
        from v12.asset_geometry import surface,box
        with self.assertRaises(ValueError):geometry.inner_floor(surface([box([0.,0.,20.],[20.,20.,40.])]))

    @skipUnless((ROOT / "assets/i2rt").is_dir(), "Requires separately obtained source assets")
    def test_finger_skin_matches_all_four_meshes(self):
        from v12.asset_sources import _yam
        for row,(_,original,_) in zip(geometry.fingers(),_yam(ROOT),strict=True):
            v,t=row[0]
            self.assertTrue(np.array_equal(v[t.reshape(-1,3)],(original*.001).astype('f4')))

    def test_one_modified_pose_fails_an_isolated_check(self):
        with TemporaryDirectory() as path:
            root=Path(path)
            for task,n in strict.BODIES.items():
                p=np.zeros((5,n,7),np.float32);p[:,:,6]=1.
                np.savez(root/'screen.npz',pose=p[:,None])
                np.savez(root/'states.npz',pose=p)
                self.assertTrue(runner.verify_replay(root,root,task)['exact'])
                p[3,0,2]+=.000001
                np.savez(root/'states.npz',pose=p)
                with self.assertRaises(ValueError):runner.verify_replay(root,root,task)

    def test_peak_height_alone_does_not_prove_transport(self):
        p=np.zeros((20,4,7));p[:,:,6]=1.
        m=np.tile(np.eye(4),(20,4,1,1))
        event=windows.Window('attempt',1,0,'body',(1,4),(5,17),(18,19),'transport')
        p[6:15,1,2]=.2
        self.assertEqual(search.delta_score(p,m,event)['credit'],0.)
        m[:,0,2,3]=m[:,1,2,3]=p[:,1,2]
        self.assertEqual(search.delta_score(p,m,event)['credit'],1.)
