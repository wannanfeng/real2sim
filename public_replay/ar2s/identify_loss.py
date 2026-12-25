"""Estimate a single passive J2 coefficient from paired directions of free motion."""
from pathlib import Path
import argparse
import numpy as np
from scipy.ndimage import maximum_filter1d
from .source import load,write
from .integrity import verify_trial


def measurements(root):
    base=load(root/'inputs.json')
    trial=root/'trials'/load(root/'summary.json')['selected']
    if base['mode']!='identified' or base['servo']!='bounded':
        raise ValueError('Expected a reference run without the additional damping')
    verify_trial(root/'evidence',trial,base)
    doc=load(trial/'construction.json')
    names={v:int(k.startswith('right')) for k,v in doc['station']['links'].items()}
    with np.load(root/'evidence/observed.npz') as z,np.load(trial/'states.npz') as s,np.load(trial/'steps.npz') as w:
        q=z['q'].astype(float)
        e=s['q'].astype(float)-q
        v=z['v'].astype(float)
        g=w['gravity'][:,-1].astype(float)
    touch=np.zeros((len(q),2),bool)
    with np.load(trial/'contacts.npz') as contacts:
        for key in ('a','b'):
            paths,idx=np.unique(contacts[key],return_inverse=True)
            arm=np.array([names.get(x.split('/')[-2],-1) for x in paths])[idx.ravel()]
            take=arm>=0
            touch[contacts['step'][take]//20,arm[take]]=True
    for j in range(2):
        free=(maximum_filter1d(touch[:,j],7)==0)&(np.arange(len(q))>=8)
        error=e[:,j*7+1]
        x=np.column_stack([v[:,j*7+1],g[:,j*8+1],error,np.gradient(error)*30])
        yield base['episode'],j,x[free]


def paired(data,min_count=3):
    cells=[]
    for ep,j,x in data:
        for edge in [-13,-10,-7,-4,-1]:
            z=x[(x[:,1]>=edge)&(x[:,1]<edge+3)]
            a=z[z[:,0]<-.3]
            b=z[z[:,0]>.3]
            if min(len(a),len(b))<min_count:
                continue
            neg,pos=np.median(a,axis=0),np.median(b,axis=0)
            dv,_,de,derivative=pos-neg
            loss=(80*de+5*derivative)/dv
            gravity=(abs(pos[1])+abs(neg[1]))/2
            cells.append(dict(episode=ep,arm=j,low=edge,negative=len(a),positive=len(b),
                              gravity=gravity,b=loss,feature=min((gravity/10)**2,1.)))
    return cells


def fit(cells):
    w=np.array([min(c['positive'],c['negative']) for c in cells])
    x=np.array([c['feature'] for c in cells])
    y=np.array([c['b'] for c in cells])
    if not len(cells) or np.dot(w*x,x)<=0:
        raise ValueError('No matched opposing motions')
    estimate=np.dot(x*w,y)/np.dot(x*w,x)
    return dict(cells=len(cells),estimate=estimate,
                rms_before=np.sqrt(np.average(y*y,weights=w)),
                rms_rounded=np.sqrt(np.average((y-round(estimate)*x)**2,weights=w)))


def identify(roots):
    data=[row for root in roots for row in measurements(root)]
    eps=[e for e,j,x in data if j==0]
    if len(set(eps))!=len(eps):
        raise ValueError('Repeated development input')
    cells=paired(data)
    return dict(development=eps,estimate=fit(cells),sensitivity={str(e):fit([c for c in cells if c['episode']!=e])
                                                              for e in eps},evidence=cells,
                scope='Local linearization, free motion only. Validate on a separate full simulation.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('studies',type=Path,nargs='+')
    parser.add_argument('--out',type=Path,required=True)
    a=parser.parse_args()
    write(a.out,identify(a.studies))
