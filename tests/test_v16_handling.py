"""A target grasp cannot erase an unintended pickup by the same hand."""
from contextlib import redirect_stdout
from io import StringIO
import json
from unittest import TestCase

import numpy as np

from v16.handling import entry
from v16.handling.carry import apply, witness


class Handling(TestCase):
    def setUp(self):
        self.poses = np.zeros((12, 4, 7))
        self.poses[:, :, 6] = 1
        self.poses[3:, :3, 2] = .03
        self.impulses = np.zeros((12, 6, 6))
        self.impulses[3:, 1, 0] = .01

    def detect(self, ids=(0,)):
        return witness(self.poses, self.impulses, list(ids), [1, 2], 2, 11, 0)

    def test_sustained_single_finger(self):
        row = self.detect()
        self.assertEqual(row["fingers"], [0])
        self.assertEqual((row["first_frame"], row["last_frame"], row["frames"]), (3, 11, 9))
        self.assertAlmostEqual(row["peak_root_rise_mm"], 30.)

    def test_requires_contact_persistent_rise_and_common_motion(self):
        self.poses[3:, 0, 2] = .001
        self.assertIsNone(self.detect())
        self.poses[3:, 0, 2] = .03
        self.poses[3:, 0, 0] = np.arange(9)*.023
        self.assertIsNone(self.detect())
        self.poses[3:, 0, 0] = 0.
        self.impulses[5:] = 0.
        self.assertIsNone(self.detect())
        self.impulses[:] = 0.
        self.assertIsNone(self.detect())

    def test_link_contact_counts_if_the_parent_lifts(self):
        self.impulses[:] = 0.
        self.impulses[3:, 2, 3] = .02
        self.assertEqual(self.detect([0, 3])["fingers"], [1])
        self.assertIsNone(self.detect([3, 0]))

    def test_separate_impulses_cannot_accumulate_into_a_grasp(self):
        self.impulses[::2] = 0.
        self.assertIsNone(self.detect())

    def test_veto_is_independent_of_score(self):
        original = dict(inspection={}, accepted=True, failed=[], status='accepted', score=.98)
        out = apply(original, dict(status='fail'))
        self.assertEqual(out['score'], .98)
        self.assertFalse(out['accepted'])
        self.assertIn('inspection.foreign_carry.fail', out['failed'])
        self.assertEqual(out['status'], 'provisional')
        self.assertEqual(original['inspection'], {})
        self.assertEqual(original['failed'], [])
        self.assertTrue(apply(original, dict(status='pass'))['accepted'])
        self.assertEqual(apply(dict(original, status='invalid'), dict(status='fail'))['status'], 'invalid')

    def test_default_and_archive_routes_are_isolated(self):
        for extra, count, version in [([], 1, '16.2'), (['--v16-1'], 1, '16.1'),
                                      (['--v16-0'], 1, '16.0'), (['--shots', '3'], 4, None),
                                      ([], 1, '16.2')]:
            stdout = StringIO()
            with redirect_stdout(stdout):
                entry.dispatch(['plan', '--task', '17', *extra])
            result = json.loads(stdout.getvalue())
            self.assertEqual(len(result['roles']), count)
            if version:
                self.assertEqual(result['policy']['version'], 'EvidenceReplay-'+version)
