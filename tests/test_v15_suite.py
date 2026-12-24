import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from tools import v15_suite as suite,v15_review as review
from experiments.io import write,sha,digest

class RegressionSuite(TestCase):
    def test_fresh_jobs_use_only_identifiers_and_budget(self):
        samples={(5,99):(Path('/not/a/fit'),dict(budget=3,pose=[12],model={'a':23})),
                 (39,487):(Path('/never/an/input'),dict(budget=1))}
        jobs=list(suite.commands(samples,Path('results'),0,None,True))
        for job,budget in zip(jobs,['3','1'],strict=True):
            folder,cmd=job
            self.assertEqual(cmd[cmd.index('--backend')+1],'python')
            self.assertEqual(cmd[cmd.index('--out')+1],str(folder))
            self.assertEqual(cmd[cmd.index('--budget')+1],budget)
            self.assertIn('--nominal',cmd)
            for forbidden in ['--shots','--configuration','--environment','--reuse-physics']:
                self.assertNotIn(forbidden,cmd)
        self.assertNotEqual(jobs[0][0],jobs[1][0])
        with self.assertRaises(ValueError):list(suite.commands(samples,Path('results'),0,25,False))

    def test_refuse_repeated_recording_or_test_panel(self):
        with TemporaryDirectory() as folder:
            path=Path(folder)
            proto=dict(mode='repair',calibration=[2],roles={'expert-1':[2]},panels={'1':[]})
            write(path/'protocol.json',proto)
            with patch.object(review,'extract',return_value=dict(task=9,episode=2)):
                with self.assertRaises(ValueError):suite.subjects([path,path])
                (path/'protocol.json').write_text(json.dumps(dict(proto,panels={'1':[6]})))
                with self.assertRaises(ValueError):suite.subjects([path])

    def test_report_binds_claimed_decisions_and_calibration(self):
        with TemporaryDirectory() as folder:
            path=Path(folder)
            proto=dict(task=1,mode='repair',version='test')
            write(path/'protocol.json',proto)
            freeze=dict(protocol=sha(path/'protocol.json'),calibration=digest([]),decisions=digest([]),selected={},calls=[])
            write(path/'freeze.json',freeze)
            base=dict(proto,selected={},calls=[],rows=[],decisions=[],freeze=sha(path/'freeze.json'))
            for k in ['rows','decisions','calls']:
                (path/'summary.json').write_text(json.dumps(dict(base,**{k:[dict(changed=True)]})))
                with self.assertRaisesRegex(ValueError,'Unverified calibration'):
                    review.extract(path)

    def test_compare_requires_same_measured_motion(self):
        a=dict(task=10,episode=1,command='source',attempts=[dict(selected=True)])
        with self.assertRaisesRegex(ValueError,'measured robot input'):
            review.card(a,dict(a,command='altered'))

    def test_control_labels_remain_separate(self):
        with self.assertRaisesRegex(ValueError,'Different calibration recordings'):
            suite.report({(1,4):None},{(1,5):None},Path('unused'))
