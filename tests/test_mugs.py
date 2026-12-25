"""CPU regression tests of the same mug surfaces that the solver receives."""
from copy import deepcopy
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from ar2s import mugs, scene


class Pieces:
    """Record primitive arguments without importing Isaac Sim or opening USD."""

    rod = scene.Maker.rod

    def __init__(self, name, o):
        self.items = []
        mugs.add(self, name, o, None)

    def piece(self, form, pos, size, color=None, rot=None, part=None):
        self.items.append((part, form, np.asarray(pos), np.asarray(size),
                           rot if rot is not None else Rotation.identity()))

    def clearance(self, points):
        distances = []
        for part, form, pos, size, rot in self.items:
            p = rot.inv().apply(points - pos)
            if form == 'box':
                q = np.abs(p) - size/2
            elif form == 'round':
                q = np.c_[np.linalg.norm(p[:, :2], axis=1) - size[0],
                          np.abs(p[:, 2]) - size[1]/2]
            else:
                raise AssertionError(f'Unexpected primitive on {part}')
            distances.append(np.linalg.norm(np.maximum(q, 0.), axis=1) +
                             np.minimum(q.max(axis=1), 0.))
        return np.min(distances, axis=0)


class MugGeometry(unittest.TestCase):
    def setUp(self):
        self.stand = scene.prototype('wooden_mug_tree_six_pegs', {})
        self.cup = scene.prototype('white_mug', {})

    def test_three_opposing_pairs(self):
        tree = self.stand
        pairs = mugs.pegs(tree)
        self.assertEqual(set(pairs), set(range(1, 7)))
        pieces = Pieces('wooden_mug_tree_six_pegs', tree)
        self.assertEqual([s[0] for s in pieces.items],
                         ['base', 'post'] + [f'peg_{i}' for i in range(1, 7)])
        for j, key in enumerate(('low', 'middle', 'high')):
            for k, sign in enumerate((1., -1.)):
                i = 1 + 2*j + k
                p, q, radius = pairs[i]
                np.testing.assert_allclose(p, [0, 0, tree[key]])
                expected = np.zeros(3)
                expected[j % 2] = sign*tree['peg_length']
                expected[2] = tree['rise']
                np.testing.assert_allclose(q-p, expected, atol=1e-14)
                _, form, center, size, rot = pieces.items[i+1]
                self.assertEqual(form, 'round')
                self.assertEqual(size[0], radius)
                np.testing.assert_allclose(center, (p+q)/2)
                np.testing.assert_allclose(rot.apply([0, 0, np.linalg.norm(q-p)]),
                                           q-p, atol=1e-14)

    def test_handle_passage_and_open_rim(self):
        for span, height in ((.024, .048), (.027, .051)):
            cup = dict(self.cup, handle_span=span, handle_h=height)
            pieces = Pieces('white_mug', cup)
            r, h = cup['radius'], cup['height']
            y = np.linspace(-.05, .05, 41)
            # A peg cylinder through the middle of the handle must clear every solid.
            sweep = np.c_[np.full_like(y, r+span/2), y, np.full_like(y, h*.55)]
            self.assertGreater(pieces.clearance(sweep).min(), self.stand['peg_r'])
            bore = np.c_[np.zeros_like(y), np.zeros_like(y), np.linspace(.025, .1, len(y))]
            self.assertGreater(pieces.clearance(bore).min(), .01)
            # Check that the loop and its joining wall physically exist as well.
            arc = mugs.handle(cup)
            self.assertLess(pieces.clearance(arc).max(), 0.)
            self.assertLess(pieces.clearance(np.array([[r-cup['wall']/2, 0, h*.55]]))[0], 0.)
            self.assertLess(pieces.clearance(np.array([[0, 0, cup['wall']/2]]))[0], 0.)

    def test_no_detached_or_closed_surfaces(self):
        for name, proto, bad in (
            ('pink_mug', self.cup, {'rod': .07, 'wall': .04, 'handle_h': .085}),
            ('wooden_mug_tree_six_pegs', self.stand,
             {'low': .001, 'middle': .114, 'high': .35, 'post_r': .099}),
        ):
            ref = dict(table=[1., .5], objects={name: dict(proto, pose=[.5, .2, 0., .001])})
            scene.validate(ref, ref)
            for field, value in bad.items():
                invalid = deepcopy(ref)
                invalid['objects'][name][field] = value
                with self.subTest(name=name, field=field), self.assertRaises(ValueError):
                    scene.validate(invalid, ref)


if __name__ == '__main__':
    unittest.main()
