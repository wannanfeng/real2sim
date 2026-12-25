"""Open mugs and a freestanding peg tree based on public top and wrist RGB.

All geometry is in metres, in the local frame of one freely moving rigid body
per object. The assembly helpers have no access to signals or simulation time.
"""
import math

import numpy as np
from scipy.spatial.transform import Rotation


def prototype(name, shape):
    """Geometric and physical priors. The dataset footprint is a placement bound."""
    if name.endswith('_mug'):
        return dict(kind='cup', radius=.035, height=.076, wall=.0024,
                    handle_span=.024, handle_h=.048, rod=.005,
                    handle_width=.010, mass=.052, mu=.54)
    if 'mug_tree' in name:
        return dict(kind='stand', radius=.074, height=.345, post_r=.0092,
                    peg_r=.0045, peg_length=.095, mass=.235, mu=.68,
                    low=.113, middle=.192, high=.272, rise=.012)
    raise ValueError(name)


def pegs(o):
    """Map peg numbers to start, end and radius in the stand frame.

    The imagery suggests three opposed pairs, with the middle pair turned
    90 degrees. Numbered sides use a local convention inferred from the task
    goal and recorded placement. The recording has no per-peg pose labels.
    """
    out = {}
    for tier, key in enumerate(('low', 'middle', 'high')):
        for j, sign in enumerate((1, -1)):
            p = np.array([0., 0., o[key]])
            a = np.pi / 2 * (tier % 2)
            delta = np.array([sign * math.cos(a) * o['peg_length'],
                              sign * math.sin(a) * o['peg_length'], o['rise']])
            out[1 + 2 * tier + j] = p, p + delta, o['peg_r']
    return out


def handle(o):
    """Semi-ellipse centerline. Both ends penetrate the side wall by half its thickness."""
    r = o['radius'] - o['wall'] / 2
    t = np.linspace(-np.pi/2, np.pi/2, 17)
    return np.c_[r + (o['handle_span'] + o['wall']/2)*np.cos(t),
                 np.zeros(len(t)), o['height']*.55 + o['handle_h']*.5*np.sin(t)]


def add(maker, name, o, b):
    """Append colliders to the existing root. Render and collide with the same pieces."""
    if o['kind'] == 'stand':
        maker.piece('round', [0, 0, .006], [o['radius'], .012], part='base')
        maker.piece('round', [0, 0, o['height']/2], [o['post_r'], o['height']], part='post')
        for i, (a, c, r) in pegs(o).items():
            maker.rod(a, c, r*2, part='peg_' + str(i))
    elif o['kind'] == 'cup':
        r, h, d = o['radius'], o['height'], o['wall']
        maker.piece('round', [0, 0, d/2], [r, d], part='bottom')
        # Tangent boxes touch at the outside corners and leave the lip open.
        for a in np.arange(36)*np.pi/18:
            maker.piece('box', [(r-d/2)*np.cos(a), (r-d/2)*np.sin(a), h/2],
                        [d, 2*r*np.tan(np.pi/36), h],
                        rot=Rotation.from_euler('z', a), part='wall')
        arc = handle(o)
        for a, c in zip(arc, arc[1:]):
            v = c-a
            rot = Rotation.from_euler('y', np.arctan2(v[0], v[2]))
            maker.piece('box', (a+c)/2,
                        [o['rod'], o['handle_width'], np.linalg.norm(v)+.0004],
                        rot=rot, part='handle')
    else:
        raise ValueError(name)


def validate(kind, o):
    """Reject disconnected parts or closed apertures before the solver runs."""
    if kind == 'cup':
        if o['wall'] >= min(o['radius'], o['height']):
            raise ValueError('Closed cup cavity')
        if o['rod'] >= min(o['handle_h'], 2*o['handle_span']):
            raise ValueError('Closed handle aperture')
        if o['handle_h'] + o['rod'] > .9*o['height']:
            raise ValueError('Handle ends outside the wall')
    elif kind == 'stand':
        if o['post_r'] >= min(o['radius'], o['peg_length']):
            raise ValueError('Peg or base fully inside post')
        z = np.asarray([o['low'], o['middle'], o['high']])
        if np.any(np.diff(z) <= 2*o['peg_r']):
            raise ValueError('Peg tiers overlap or have reversed order')
        if z[0]-o['peg_r'] <= .012 or z[-1]+o['peg_r'] >= o['height']:
            raise ValueError('Peg roots outside the usable post')
    else:
        raise ValueError(kind)
