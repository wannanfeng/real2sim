"""Static button registration from measured-state pad sweeps and overhead F0.

Only offline fitting is done here. The hypotheses are single reset transforms
and shared coefficients. No task-object pose or robot control stream is emitted.
"""
import argparse
from functools import lru_cache
from pathlib import Path

import numpy as np

from experiments.io import load, write, plain, sha, digest
from . import press, priors, strict, environment

# Engineering bounds. At the three F0 centers one overhead pixel spans about
# 3 mm. The held-out station screw p95 is 7.45 px. The older station height
# was assumed and wrist estimates vary by several mm with arm and viewpoint.
RADIUS_MM = 15.
HEIGHT_MM = 12.
HZ = 240
SUB = HZ // 30
# A least-squares paraboloid on the upper SDK hull inside radius 25 mm gives
# curvature radius 76.28 mm. A 39.66 mm approximate post-settle apex left
# 0.2 to 1.9 mm residuals in E159's first solver runs. Approximate this bias
# with a 1.30 mm downward intercept correction and a Y slope. These constants
# affect the offline ranking only. PhysX always gets the original SDK hulls.
DOME_RADIUS_MM = 76.
APEX_MM = 38.36
BIAS_MM = (0., -4.)
NO_SAMPLE = 50.
# One engineering hypothesis shared by the three buttons in both demos.
# Net at the 2.7 mm switch point is 1.29 N, near the switch analogues.
SPRING = dict(stiffness=455, damping=4.4, cap_mass=.019)



@lru_cache(maxsize=1)
def _parts():
    from arm21 import fingers21
    out = []
    for shapes in fingers21():
        pieces = []
        for raw, _ in shapes:
            p = np.asarray(raw, float) * 1000.
            lo, hi = p.min(axis=0), p.max(axis=0)
            pieces.append((p, (lo + hi) / 2, (hi - lo) / 2))
        out.append(pieces)
    return out


def _collect(transforms, side, xy, limit=56.):
    """Broad phase uses each original hull's oriented bounding box."""
    points, indices = [], []
    for j in range(2*side, 2*side+2):
        a = transforms[:, j, :3, :3]
        t = transforms[:, j, :3, 3] * 1000. - np.r_[xy, 0.]
        for p, c, box in _parts()[j]:
            center = a @ c + t
            half = np.abs(a) @ box
            use = (center[:, 2]-half[:, 2] < limit) & (
                (np.abs(center[:, :2])-half[:, :2]) < 36.5 + RADIUS_MM).all(axis=1)
            ids = np.flatnonzero(use)
            for k in range(0, len(ids), 64):
                sl = ids[k:k+64]
                xyz = p @ a[sl].transpose(0, 2, 1) + t[sl, None]
                ix, iv = np.where(xyz[:, :, 2] < limit)
                if len(ix):
                    points.append(xyz[ix, iv])
                    indices.append(sl[ix])
    if not indices:
        return np.empty((0, 3)), np.empty(0, int)
    return np.concatenate(points), np.concatenate(indices)


def _gap(points, centers):
    """A quadratic dome makes minimum pad clearance a nearest-neighbor query."""
    from scipy.spatial import cKDTree
    if not len(points):
        return np.full(len(centers), NO_SAMPLE)
    xyz = points.copy()
    z0 = xyz[:, 2].min()
    xyz[:, 2] = np.sqrt((xyz[:, 2] - z0) * (2. * DOME_RADIUS_MM))
    # Distance in the auxiliary Z dimension encodes vertical clearance.
    query = np.column_stack((centers + np.asarray(BIAS_MM), np.zeros(len(centers))))
    dist, _ = cKDTree(xyz).query(query)
    return dist**2 / (2. * DOME_RADIUS_MM) + z0 - APEX_MM


def _sweep(ep, centers):
    press.setup(ep)
    from arm21 import forward
    c = press.case(ep)
    q = strict.source(c['obs'])
    t = strict.interpolate(q, SUB)
    f = np.concatenate([forward(t[i:i+512], c["fixed"]["offset"])[1][:, :4]
                        for i in range(0, len(t), 512)])
    layout = np.array(load(press.packet(ep)/'layout.json'))
    gaps = []
    for w in c["windows"]:
        a, b = (w["start"]-1)*SUB+1, w["end"]*SUB+1
        pp, idx = _collect(f[a:b], int(w['arm']=='right'), layout[w['button'], :2])
        offset = (idx+a)/SUB - w["peak_frame"]
        middle = np.abs(offset) <= 6
        gaps.append([_gap(pp[middle], centers), _gap(pp[~middle], centers),
                     _gap(pp[idx>=b-a-SUB], centers)])
    return c, layout, np.array(gaps)


def _grid(step=1.):
    u, v = np.mgrid[-RADIUS_MM:RADIUS_MM+step/2:step, -RADIUS_MM:RADIUS_MM+step/2:step]
    m = np.hypot(u,v)<=RADIUS_MM
    return np.column_stack((u[m],v[m]))


def _search(c, gaps, centers):
    """Solve three separable horizontal fits at each common table height.

    Hold 0.30 mm inside the nominal trigger and travel limits. Discourage
    extended contact outside a local +/-6-frame peak region, favor release
    at the window boundary and penalize large F0 registration changes.
    These are fitting preferences. Scoring uses the original windows.
    """
    ids = np.array([w['button'] for w in c['windows']])
    h = np.arange(3., HEIGHT_MM + .01, .1)
    costs, choices = [], []
    for button in range(3):
        near, far, end = gaps[ids == button].transpose(1, 0, 2)
        lo = near.max(axis=0)
        hi = np.minimum(near, far).min(axis=0)
        release = end.min(axis=0)
        dwell = far.min(axis=0)
        deficit = np.maximum(lo[None] + c["fixed"]["threshold_mm"] + .3 - h[:,None], 0.)
        over = np.maximum(h[:,None] - hi[None] - c["fixed"]["stroke_mm"] + .3, 0.)
        trapped = np.maximum(h[:,None] - release[None] + .1, 0.)
        early = np.maximum(h[:,None] - dwell[None] - .3, 0.)
        loss = deficit**2 + over**2 + trapped**2 + .05*early**2
        loss += .01*np.sum(centers**2, axis=1)[None]/RADIUS_MM**2
        choices.append(np.argmin(loss, axis=1))
        costs.append(np.min(loss, axis=1))
    score = np.sum(costs,axis=0)
    t = int(np.argmin(score))
    ix = np.array(choices)[:,t]
    return float(score[t]), round(float(h[t]), 2), centers[ix], gaps[np.arange(len(ids)), :, ix[ids]]


def _candidate(case, layout, xy, h, reason):
    ep = case["episode"]
    if np.max(np.linalg.norm(xy, axis=1)) > RADIUS_MM or abs(h) > HEIGHT_MM:
        raise ValueError("Outside press calibration bounds")
    x = layout.copy()
    x[:3, :2] = (x[:3, :2] + xy).round(3)
    model = dict(priors.default(case), **SPRING)
    priors.validate(priors.catalogue(case), model)
    text = (f"E{ep}. Static fit from registered overhead F0 centers, 240 Hz measured FK sweep "
            f"and J2 minus J3 load peaks. {reason} All robot and solver inputs remain locked.")
    result = dict(layout=x.tolist(), table_mm=h, model=model, evidence=text)
    return environment.validate(17, ep, result)


def _projection(ep, candidate):
    """F0 consistency proxy in pixels at the same dome midheight as the packet."""
    from common import mesh
    s = load(press.CORE/'station.json')
    cam = s['desk_cameras']['C']
    vertices = mesh(3)[0]
    mid = .5*(vertices[:, 2].min()+vertices[:, 2].max()) + candidate['table_mm']
    xy = np.array(candidate['layout'])[:3, :2]
    world = np.column_stack((xy, np.full(len(xy), mid)))
    pts = world @ np.array(cam['world_to_camera_R']).T + cam['world_to_camera_t_mm']
    x, y = (pts[:, :2] / pts[:, 2:]).T
    k1, k2, p1, p2, k3 = s['topdown_distortion']
    r2 = x*x + y*y
    scale = 1. + r2*(k1+r2*(k2+r2*k3))
    u = x*scale + 2*p1*x*y + p2*(r2+2*x*x)
    v = y*scale + 2*p2*x*y + p1*(r2+2*y*y)
    k = np.array(s['topdown_K'])
    uv = np.column_stack((u, v))*k.diagonal()[:2] + k[:2, 2]
    measured = np.array(load(press.packet(ep)/'anchors.json')['cap_centers_px'])
    return dict(cap_center_px=measured, projected_midheight_px=uv.round(4),
                center_residual_px=np.linalg.norm(measured-uv, axis=1).round(4),
                held_out_p95_px={key: s['held_out'][key]['p95'] for key in ('screw', 'led')},
                station_sha256=sha(press.CORE/'station.json'),
                caveat='F0 centers supplied the nominal XY. Held-out residuals describe other station '
                       'features. Neither provides ground truth for the contact centers or table height.')


def _report(c, layout, candidate, gaps):
    ep = c['episode']
    rows = []
    def observed_gap(a):
        return None if a == NO_SAMPLE else round(float(a), 4)
    for w, (near, far, end) in zip(c['windows'], gaps, strict=True):
        rows.append(dict(stage=w['id'], arm=w['arm'], button=w['object'],
                         peak_frame=w['peak_frame'], frames=[w['start'], w['end']],
                         initial_fk_offset_mm=round(w['off_center_mm'], 4),
                         local_gap_mm=observed_gap(near), outside_local_gap_mm=observed_gap(far),
                         end_gap_mm=observed_gap(end),
                         estimated_peak_travel_mm=None if near == NO_SAMPLE else
                         round(max(candidate['table_mm'] - near, 0.), 4)))
    model, fixed = candidate['model'], c['fixed']
    force = model['stiffness']*(fixed['preload_mm']+fixed['threshold_mm'])/1000 - 9.81*model['cap_mass']
    return plain(dict(
        task=17, episode=ep, scope='Development calibration on measured follower state. No holdout claim.',
        source_sha256=sha(c['obs']), environment_sha256=digest(candidate), hz=HZ,
        instruction_supported=load(press.packet(ep)/'reference.json')['instruction_supported'],
        table_fit_mm=candidate['table_mm'], table_search_mm=[3., HEIGHT_MM],
        xy_bound_mm=RADIUS_MM, xy_fit_mm=(np.array(candidate['layout'])[:3, :2]-layout[:3, :2]).round(3),
        projection=_projection(ep, candidate),
        actuation_net_N=round(force, 5),
        model_evidence='Engineering hypothesis based on v11.priors switch analogues and E159 '
                       'drift observations. Damping and cap mass are not independently identified.',
        screening=dict(radius_mm=DOME_RADIUS_MM, effective_apex_mm=APEX_MM, bias_mm=BIAS_MM,
                       basis='Upper SDK convex vertices within radius 25 mm. Effective intercept and '
                             'slope estimated from E159 development residuals. The parabolic surface '
                             'is an offline approximation without rim clipping. Actual contact depends '
                             'on the cooked hulls and the free base in PhysX.',
                       windows='All measured-FK substeps of each registered arm-button attempt. '
                               'Local region is within six frames of the effort peak. End is the '
                               'last recorded frame interval. Gaps use nominal table height and fitted '
                               'horizontal centers. Null means no vertices passed broad phase.'),
        stages=rows))


def propose(ep):
    """Return fresh static hypotheses and evidence. No retained fitted layouts or scores are consulted."""
    grid = _grid()
    c, layout, gaps = _sweep(ep, grid)
    loss, h, shifts, selected_gaps = _search(c, gaps, grid)
    candidate = _candidate(c, layout, shifts, h,
                           'Minimize short travel, hard stops, late release and early contact on the '
                           'sampled hulls. Use the shared spring hypothesis near 1.29 N net at actuation.')
    report = _report(c, layout, candidate, selected_gaps)
    report.update(screening_loss=loss, grid_size=len(grid), height_step_mm=.1, xy_step_mm=1.)
    return [candidate], report


def refine(ep, folder):
    """One physical residual update for a completed development solve.

    Within a stroke the first-order response to a small height change is
    approximately 1:1. Prefer a common lift correction for repeated presses.
    A single deep touch can instead be centered in its available travel by
    an independent XY fit. Use one complete replay to check the prediction.
    """
    folder = Path(folder)
    old = environment.validate(17, ep, load(folder/'environment.json'))
    obs = load(folder/'measurement.json')
    proof = obs['strict']
    case = press.case(ep)
    if (not proof['verified'] or proof['episode'] != ep or proof['obs_sha256'] != sha(case['obs'])
            or obs['registration']['environment_sha256'] != digest(old)
            or old['model'] != dict(priors.default(case), **SPRING)):
        raise ValueError("Expected a measured-state press solve with the shared model")
    grid = _grid()
    offsets = (np.array(old['layout'])[:3, :2] - np.array(environment.baseline(17, ep))[:3, :2]).round(3)
    grid = np.vstack([grid, offsets])
    c, layout, gaps = _sweep(ep, grid)
    ids = np.array([w['button'] for w in c['windows']])
    rows = [obs['diagnostics']['presses'][w['id']] for w in c['windows']]
    travel = np.array([p['max_stroke_mm'] for p in rows])
    trigger, stop = c['fixed']['threshold_mm'], c['fixed']['stroke_mm']
    repeated = np.bincount(ids)[ids] > 1
    # Capped motion can hide excess compression. A 0.1 mm interior stop
    # target and 0.05 mm clearance at unresolved contacts are diagnostics.
    over = max([x - stop + .1 for x in travel[repeated] if x > stop] + [0.])
    stuck = max([p['reset_mm'] + .05 for p in rows if p['reset_mm'] > .05] + [0.])
    lower = float(np.max(trigger + .01 - travel))
    dh = max(lower, -max(stuck, over))
    h = round(float(np.clip(old['table_mm'] + dh, 3., HEIGHT_MM)), 2)
    ix = np.arange(len(grid)-3, len(grid))
    for stage in np.flatnonzero(~repeated):
        k = ids[stage]
        expected = travel[stage] + h - old['table_mm']
        if expected > stop or expected < trigger:
            target = (stop + trigger)/2
            delta = gaps[stage, 0] - gaps[stage, 0, ix[k]]
            loss = (expected-target-delta)**2 + .001*np.sum((grid-offsets[k])**2, axis=1)
            ix[k] = np.argmin(loss)
    candidate = _candidate(c, layout, grid[ix], h,
                           'Update the common plane from observed peak and end strokes, and use '
                           'lateral alignment for isolated travel outside the slider range. '
                           'Keep the same physical model.')
    report = _report(c, layout, candidate, gaps[np.arange(len(ids)), :, ix[ids]])
    report.update(previous_measurement_sha256=sha(folder/'measurement.json'),
                  previous_peak_mm=travel.tolist(), height_change_mm=round(h-old['table_mm'], 3))
    return [candidate], report


def selected(ep):
    """Reproduce the archived static development fits, separate from fresh proposal generation."""
    if ep == 159:
        h, xy = 7.02, [(-2.5, 8.7), (8., 5.), (0., 0.)]
        reason = ('The inter-press dwell F267–276 needs physical clearance, while the F158 press '
                  'is 0.13 mm short with C. Move the left cap slightly right toward that sweep to '
                  'preserve travel and continue constraining the height with that dwell. '
                  'The softer spring near analogue actuation force avoided middle base drift.')
    elif ep == 157:
        h, xy = 9.08, [(5., 14.), (8., 1.), (7., 13.)]
        reason = ('The first 157 registration generated extra impulse near the lower slider stop '
                  'at F469. Lower the table while preserving independent triggers at F492, F635. '
                  'Keep the 159 model and all horizontal initial estimates fixed for this ablation.')
    else:
        raise ValueError('No retained calibration for this episode. Use propose(ep).')
    return _candidate(press.case(ep), np.array(environment.baseline(17, ep)), np.asarray(xy), h, reason)


def inspect_selected(ep):
    candidate = selected(ep)
    xy = (np.array(candidate['layout'])[:3, :2] - np.array(environment.baseline(17, ep))[:3, :2]).round(3)
    c, layout, gaps = _sweep(ep, xy)
    which = [w['button'] for w in c['windows']]
    return [candidate], _report(c, layout, candidate, gaps[np.arange(len(which)), :, which])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--episode', type=int, required=True)
    p.add_argument('--candidate', type=Path, required=True)
    p.add_argument('--report', type=Path, required=True)
    group = p.add_mutually_exclusive_group()
    group.add_argument('--selected', action='store_true')
    group.add_argument('--refine', type=Path, metavar='SOLVE_FOLDER')
    args = p.parse_args()
    if args.selected:
        candidates, report = inspect_selected(args.episode)
    elif args.refine is not None:
        candidates, report = refine(args.episode, args.refine)
    else:
        candidates, report = propose(args.episode)
    write(args.candidate, candidates[0])
    write(args.report, report)


if __name__ == '__main__':
    main()
