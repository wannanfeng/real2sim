"""Review reference conflicts without altering any scores, goals or simulator edges."""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np
from .source import load,write
from .eval_data import HANDS,tip_frames
from .registration import unproject
from .study import review


def rebound(z):
    """Largest interior rise with lower points on both sides, in the original units."""
    z=np.asarray(z,float)
    if z.ndim!=1 or not len(z) or not np.isfinite(z).all():
        raise ValueError('Need a finite nonempty height trace')
    bound=np.maximum(np.minimum.accumulate(z),np.minimum.accumulate(z[::-1])[::-1])
    return float(np.max(z-bound))


def inspect(root):
    summary=review(root)
    if summary['task']!=17:
        raise ValueError('This review requires physical switches')
    run=root/'trials'/summary['selected']
    info=load(run/'construction.json')
    v=load(run/'verdict.json')
    with np.load(root/'evidence/observed.npz') as d:
        measured,commanded=[tip_frames(d[k],info) for k in ('q','action')]
    cycles=[]
    for a,b in zip(v['events'],v['events'][1:]):
        if a['arm']!=b['arm'] or a['object']!=b['object']:
            continue
        hand=HANDS.index(a['arm'])
        start,end=a['peak'],b['peak']
        travel=[rebound(p[hand][start:end+1,2,3]*1000) for p in (measured,commanded)]
        cycles.append(dict(hand=a['arm'],button=a['object'],peaks=[start,end],
                           measured_rebound_mm=travel[0],command_fk_rebound_mm=travel[1]))
    camera=info['calibration']['camera']
    cap=info['calibration']['evidence'][1]['confirm_button']
    pos=unproject(camera,cap[:2],cap[2]*.001)[0]
    # For a requested confirmation, record the closest approach after the final
    # counting effort. No conclusion is inferred from this distance alone.
    after=max((e['peak'] for e in v['events'] if e['object']!='confirm_button'),default=0)
    approach={}
    for j,arm in enumerate(HANDS):
        q=measured[j][after:,:3,3]
        dist=np.linalg.norm(q-pos,axis=1)
        approach[arm]=dict(frame=int(after+dist.argmin()),min_tcp_distance_mm=float(dist.min()*1000),
                           min_z_mm=float(q[:,2].min()*1000))
    return dict(episode=summary['episode'],reference=v['reference'],pairs=cycles,after=after,confirm=approach,
                note='Raw peaks and raw edges are retained. Review an uninterrupted descent in source RGB before interpreting duplicate peaks.')


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('study',type=Path)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    write(a.out,inspect(a.study))
