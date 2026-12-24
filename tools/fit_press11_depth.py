"""Depth cross-check for a fixed development fit. No robot or asset edits.

Run with the controller interpreter and the original RoboDojo mirror.
This intentionally does not infer contact force or switch state from depth.
"""
import argparse
import os
from pathlib import Path

import numpy as np

from experiments.io import ROOT, load, write, sha
from experiments.new_press import video
from v11 import press, sensors, strict, environment


def rays(camera):
    """Invert Brown-Conrady radial/tangential distortion in the wrist frame."""
    v, u = np.mgrid[8:350:3, 10:630:3]
    use = (u < 109) | (u > 520) | ((v < 64) & ((u < 206) | (u > 460)))
    u, v = u[use], v[use]
    k = np.array(camera['K'])
    target = ((np.column_stack((u, v)) - k[:2, 2]) / k.diagonal()[:2]).T
    k1, k2, p1, p2, k3 = camera['distortion']
    x, y = target
    for _ in range(10):
        r2 = x*x + y*y
        tang = np.array([2*p1*x*y + p2*(r2+2*x*x), 2*p2*x*y + p1*(r2+2*y*y)])
        x, y = (target - tang) / (1 + r2*(k1+r2*(k2+r2*k3)))
    return np.column_stack((x, y, np.ones(len(x)))), v, u


def _summary(z):
    if len(z) == 0:
        return {'n': 0}
    return dict(n=len(z), p05_median_p95_mm=np.quantile(z, [.05, .5, .95]).round(3).tolist())


def _desk(pts, layout):
    """Exclude projected buttons, numeral pieces, edges and far depth returns."""
    good = ((pts[:, :2] > [25., 25.]) & (pts[:, :2] < [1175., 585.])).all(1)
    good &= np.abs(pts[:, 2]) < 30.
    for row in layout:
        good &= ((pts[:, :2] - row[:2])**2).sum(1) > 65.**2
    return good


def crosscheck(ep, candidate):
    press.setup(ep)
    from arm21 import robot, BASES
    c = press.case(ep)
    environment.validate(17, ep, candidate)
    folder = press.packet(ep)
    meta = load(folder/'metadata.json')
    q = strict.source(c['obs'])
    root = Path(os.environ.get('ROBO_HF', ROOT.parents[1]/'hf_datasets/real-robodojo-teleop-500'))
    index = sensors._index(root)
    top, _ = video(meta, 'topdown_depth')
    sources = {'obs.npz': sha(c['obs']), 'cameras.json': sha(press.CORE/'cameras.json')}
    report = dict(episode=ep, table_fit_mm=candidate['table_mm'], sources=sources,
                  topdown_depth_shard_present=(root/top).is_file(), wrist={},
                  method='Outer wrist depth regions, 3-pixel spacing. Five frames per load peak. '
                         'Unproject in registered measured FK at 30 Hz. Exclude edges and projected '
                         '65 mm neighborhoods of all nominal props. Reject absolute Z above 30 mm. '
                         'Pooled pixels are correlated. Percentiles describe their residual spread. '
                         'Camera lag, depth quantization, extrinsics and foreground returns remain confounded.')
    cameras = load(press.CORE/'cameras.json')['stations']['se3-labs-yam-3']['cameras']
    for arm in ('left', 'right'):
        key = 'wrist_' + arm
        name, offset = video(meta, key+'_depth')
        if not (root/name).is_file():
            report['wrist'][arm] = dict(status='missing', name=name)
            continue
        source = sensors._checked(root/name, index[name])
        sources[name] = index[name]
        peaks = [w['peak_frame'] for w in c['windows'] if w['arm'] == arm]
        if not peaks:
            report['wrist'][arm] = dict(status='no active windows')
            continue
        frames = sorted({j for f in peaks for j in range(f-2, f+3) if 0 <= j < len(q)})
        images = sensors._decode(source, offset, frames, True)
        m = robot(q[frames], np.array(BASES)+np.array(c['fixed']['offset']))[0][arm+'_camera']
        r, v, u = rays(cameras[key]['views']['left'])
        samples = {}
        initial = load(folder/'layout.json')
        for frame, mat in zip(frames, m, strict=True):
            depth = images[frame][v, u]
            pts = mat[:3, 3]*1000. + (r @ mat[:3, :3].T)*depth[:, None]
            samples[frame] = pts[_desk(pts, initial) & (depth > 0), 2]
        by_peak = {str(f): _summary(np.concatenate([a for t, a in samples.items() if abs(t-f)<=2]))
                   for f in peaks}
        pooled = np.concatenate(list(samples.values()))
        side = dict(status='available' if len(pooled) else 'unusable',
                    pooled=_summary(pooled), by_peak=by_peak, frames=frames)
        if len(pooled):
            side['table_fit_minus_median_mm'] = round(float(candidate['table_mm'] - np.median(pooled)), 3)
        report['wrist'][arm] = side
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--episode', type=int, required=True)
    p.add_argument('--candidate', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    result = crosscheck(args.episode, load(args.candidate))
    write(args.out, result)
    print({k: v.get('pooled', v.get('status')) for k, v in result['wrist'].items()})
