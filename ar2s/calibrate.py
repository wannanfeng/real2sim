"""Identify a fixed station response from the two known free-motion experiments.

The two simulator outputs approximate the local change in measured angle per
unit gravity feedforward. Equal-index least squares shares a value across arms.
This is a model estimate, with no adjustment to raw targets or timestamps.
"""
from pathlib import Path
import argparse
import numpy as np
from .source import load,write,sha
from .robot import Control


def estimate(real,unity,vendor):
    views=[z.astype(float).reshape(-1,2,7)[:,:,:6] for z in (real,unity,vendor)]
    target,baseline,probe=views
    change=probe-baseline
    result=np.ones(8)
    for i in (1,2,3):
        x=change[:,:,i].ravel()
        y=(target-baseline)[:,:,i].ravel()
        if np.sqrt(np.mean(x*x))<1.e-4:
            raise ValueError('Unobservable gain')
        result[i]+=(Control().gravity_factor[i]-1.)*np.dot(x,y)/np.dot(x,x)
    if np.min(result)<=0 or not np.isfinite(result).all():
        raise ValueError('Invalid fitted force factor')
    return result.tolist()


def identify(data,unity,vendor,frames=90):
    src=load(data/'episode.json')
    if not 1<=frames<=src['frames']:
        raise ValueError('Invalid calibration interval')
    with np.load(data/'observed.npz') as z:
        real=z['q']
        actions=z['action']
    sims=[]
    for mode,path in [('unity',unity),('vendor',vendor)]:
        doc=load(path/'construction.json')
        expected=list(Control().gravity_factor) if mode=='vendor' else [1.]*8
        if doc['station']['control']['gravity_factor']!=expected:
            raise ValueError('Wrong station profile')
        if sims and (base['configuration']!=doc['configuration'] or base['profile']!=doc['profile']):
            raise ValueError('Physical scene changed across force probes')
        base=doc
        with np.load(path/'contacts.npz') as hits:
            either=np.char.startswith(hits['a'],'/World/E000/') | np.char.startswith(hits['b'],'/World/E000/')
            if np.any(hits['step'][either]<frames*(doc['hz']//30)):
                raise ValueError('Choose a prefix before simulated robot contact')
        with np.load(path/'states.npz') as sim:
            if not np.array_equal(actions,sim['commands']):
                raise ValueError('Invalid comparison across commands')
            sims.append(sim['q'][:frames])
    return dict(reference_episode=src['episode'],source_action_sha256=src['action_sha256'],
                frames=[0,frames],station_hashes=[sha(k/'states.npz') for k in (unity,vendor)],
                gravity_factor=estimate(real[:frames],*sims),
                scope='Shared per-joint coefficients from one pre-contact prefix. These may absorb model error. '
                      'Re-evaluate outside the calibration window without refitting.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('data','unity','vendor','out'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--frames',type=int,default=90)
    a=p.parse_args()
    write(a.out,identify(a.data,a.unity,a.vendor,a.frames))
