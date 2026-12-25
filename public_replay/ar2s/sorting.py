"""Static sorting props inferred from public RGB and measured jaw spacing.

Each piece is a physical collider with the same visible surface. The only
joints here connect neighboring strap segments to their own watch.
"""
from math import sin, cos, pi


def defaults(kind):
    if kind == 'watch':
        return dict(lug_ratio=.5, glass_ratio=1.)
    if kind == 'pepper':
        return dict(crown_ratio=.72)
    return {}


def validate(kind, obj):
    if kind == 'watch':
        if not 0. < obj['glass_ratio'] <= 1.:
            raise ValueError('Glass must fit within the case width')
        height = obj['thickness']
        offset = obj['lug_ratio'] * height
        half = obj['strap_thickness'] / 2
        if not half <= offset <= height - half:
            raise ValueError('Watch straps must attach within case thickness')
    if kind == 'pepper' and obj['crown_ratio'] < .72:
        raise ValueError('Pepper crowns must clear the table')


def add(maker, name, obj, root):
    """Build one compound pepper or one articulated watch with a single case."""
    if obj['kind'] == 'watch':
        _watch(maker, name, obj, root)
        return True
    if obj['kind'] != 'pepper':
        return False

    # Radius fixes the transverse lobe scale. The cap elevation can be
    # identified separately when a second pickup occurs far above the table.
    r = obj['radius']
    lobe = r * .72
    crown = r * obj['crown_ratio']
    for i in range(4):
        x, y = r * .33 * cos(i*pi/2), r * .33 * sin(i*pi/2)
        if crown > lobe:
            maker.piece('round', [x, y, crown/2], [lobe, crown], part='lobe')
        maker.piece('ball', [x, y, crown], lobe, part='crown')
    maker.piece('round', [0, 0, crown + r*.68], [r*.13, r*.66], (.28, .65, .3), part='stem')
    return True


def _watch(maker, name, obj, root):
    """Use the public wrist-view case silhouette and two flexible half bands."""
    r, h = obj['case_width']/2, obj['thickness']
    if 'smartwatch' in name:
        maker.piece('box', [0, 0, h/2], [r*2, r*1.91, h], (.05, .08, .10), part='case')
    elif obj['glass_ratio'] < 1.:
        # The smaller top face leaves a metal shoulder on either side.
        maker.piece('round', [0, 0, h*.4], [r, h*.8], (.62, .65, .69), part='case')
        maker.piece('round', [0, 0, h*.9], [r*obj['glass_ratio'], h*.2], (.94, .92, .84), part='glass')
    else:
        maker.piece('round', [0, 0, h/2], [r, h], (.62, .65, .69), part='case')

    # The first hinge lies at the outer edge of the case. Offsetting each
    # segment's local origin keeps all initial world-space anchors coincident.
    length = obj['strap_length']/5
    lug = obj['lug_ratio'] * h
    for side, label in [(-1, 'L'), (1, 'R')]:
        prev = root
        for j in range(5):
            path = maker.body(label + str(j), lug-h/2, obj['strap_mass']/10)
            center = side*(r + length*(j+.5))
            pivot = side*(r + length*j)
            maker.piece('box', [center, 0, h/2],
                        [length*.99, obj['strap_width'], obj['strap_thickness']], part='band')
            maker.joint(prev, path, True, [pivot, 0, h/2 if j else lug], [pivot, 0, h/2],
                        obj['bend'] if j else obj['lug'], obj['damping'], 80.)
            prev = path
