"""UI overlays must use the verified paired solves from the selected trial."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from experiments.io import sha, write
from tools.v16_inspect import matched_clocks


class PairedPlayback(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.pose = np.zeros((4, 2, 7))
        self.pose[:, :, 6] = 1.
        folder = self.root / 'diagnostics' / 'run'
        folder.mkdir(parents=True)
        traces = {}
        for multiple in (1, 2):
            f = folder / f'x{multiple}.npz'
            span = np.zeros((1 + 3*multiple, 2, 7))
            span[:, :, 6] = 1.
            span[-1, 0, 0] = .2*(multiple-1)
            np.savez(f, pose=span, hz=30*multiple)
            traces[f.name] = sha(f)
        self.fine = folder / 'x2.npz'
        receipt = self.root / 'receipts' / 'run-probe.json'
        write(receipt, dict(response=dict(traces=traces)))
        write(self.root/'reviews'/'a'/'probe.json',
              dict(same_clock=dict(hz=30), convergence=[dict(hz=60, reference_hz=30)]))
        self.row = dict(id='a', run='run', simulation=dict(probe=sha(receipt)))

    def test_compares_same_instants(self):
        base, hz, fine = matched_clocks(self.root, self.row, self.pose)
        self.assertEqual((base, hz, fine.shape), (30, 60, self.pose.shape))
        self.assertEqual(fine[-1, 0, 0], .2)

    def test_reject_changed_primary(self):
        self.pose[-1, 0, 1] = 1.
        with self.assertRaises(ValueError):
            matched_clocks(self.root, self.row, self.pose)

    def test_reject_changed_finer_trace(self):
        with self.fine.open('ab') as stream:
            stream.write(b'changed')
        with self.assertRaises(ValueError):
            matched_clocks(self.root, self.row, self.pose)
