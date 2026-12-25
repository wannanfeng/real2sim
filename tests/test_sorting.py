"""CPU tests of the public sorting assemblies before cooking PhysX geometry."""
import unittest
from unittest.mock import MagicMock

from ar2s import scene, sorting


def make(name, **edits):
    shape = scene.prototype(name, dict(circle_radius=.04))
    shape.update(sorting.defaults(shape['kind']))
    shape.update(edits)
    sorting.validate(shape['kind'], shape)
    maker = MagicMock()
    maker.body.side_effect = lambda part, dz, mass: part
    if not sorting.add(maker, name, shape, 'root'):
        raise AssertionError('Sorting builder did not handle ' + name)
    return maker, shape


class Sorting(unittest.TestCase):
    def test_band_anchors_meet_in_the_initial_frame(self):
        for ratio in (.18, .50, .76):
            maker, obj = make('yellow_band_watch', lug_ratio=ratio)
            self.assertEqual(maker.body.call_count, 10)
            self.assertEqual(maker.joint.call_count, 10)
            bodies = [call.args for call in maker.body.call_args_list]
            self.assertAlmostEqual(sum(b[2] for b in bodies), obj['strap_mass'])
            origin = {'root': 0., **{key: dz for key, dz, _ in bodies}}
            for call in maker.joint.call_args_list:
                parent, child, angular, a, b, k, damping, travel = call.args
                self.assertTrue(angular)
                self.assertGreater(k, 0.)
                self.assertGreater(damping, 0.)
                self.assertGreater(travel, 0.)
                self.assertEqual(a[:2], b[:2])
                self.assertAlmostEqual(origin[parent] + a[2], origin[child] + b[2])

    def test_case_matches_public_wrist_view(self):
        for name, form in [('black_smartwatch', 'box'), ('red_band_watch', 'round')]:
            maker, obj = make(name)
            pieces = maker.piece.call_args_list
            self.assertEqual(pieces[0].kwargs['part'], 'case')
            self.assertEqual(pieces[0].args[0], form)
            self.assertEqual([c.kwargs['part'] for c in pieces[1:]], ['band'] * 10)

    def test_glass_is_inset_and_rests_on_case(self):
        maker, obj = make('yellow_band_watch', glass_ratio=.89, lug_ratio=.19)
        rim, glass = maker.piece.call_args_list[:2]
        self.assertEqual(glass.kwargs['part'], 'glass')
        self.assertLess(glass.args[2][0], rim.args[2][0])
        self.assertAlmostEqual(rim.args[1][2]+rim.args[2][1]/2, glass.args[1][2]-glass.args[2][1]/2)
        self.assertAlmostEqual(glass.args[1][2]+glass.args[2][1]/2, obj['thickness'])
        with self.assertRaises(ValueError):
            make('yellow_band_watch', glass_ratio=1.04)

    def test_reject_invalid_attachment_and_crown(self):
        for ratio in (.02, .95):
            with self.assertRaises(ValueError):
                make('yellow_band_watch', lug_ratio=ratio)
        with self.assertRaises(ValueError):
            make('red_bell_pepper', crown_ratio=.58)

    def test_pepper_stands_on_the_table(self):
        for ratio in (.72, 1.45):
            maker, _ = make('red_bell_pepper', crown_ratio=ratio)
            lower = []
            for call in maker.piece.call_args_list:
                form, pos, dim = call.args[:3]
                lower.append(pos[2] - (dim if form == 'ball' else dim[1] / 2))
            self.assertAlmostEqual(min(lower), 0.)
            self.assertEqual(sum(abs(x) < 1.e-9 for x in lower), 4)
            maker.body.assert_not_called()
