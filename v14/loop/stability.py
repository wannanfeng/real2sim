"""Return drifting assets toward independent F0 anchors at common support heights."""
from copy import deepcopy
import numpy as np
from v11 import environment
from v12 import pose
from v13 import support_search,calibration
from ..pressure import scan
from v11.metric import RULES

def explore(ep,config,ranked,n=18):
    """Vary only drifting bodies over their F0-feasible disks. Sample joint heights conservatively."""
    from scipy.stats import qmc
    case,base,g,gaps=scan(ep)
    fit=config['calibration']
    cams,levels,_=calibration._resolve(17,ep,fit)
    marks=calibration.sources(17,ep)[1]
    out=[]
    best=ranked[0]['environment']
    failed=np.asarray([x['drift_mm'] for x in ranked]).min(axis=0)>RULES['press_drift_mm']
    if not failed.any():return []
    points=qmc.Halton(7,scramble=False).random(n+1)[1:]
    for sample in points:
        height=round(float(best['table_mm']-sample[-1]*1.5),4)
        if pose._plane(levels,height)['status']!='pass':continue
        e=deepcopy(best);e['table_mm']=height
        for k in range(3):
            good=support_search._feasible(cams,marks,base,k,height,g)
            if not good.any():break
            cloud=g[good]
            aim=np.array(e['layout'][k][:2])-base[k,:2]
            if failed[k]:
                u,v=sample[2*k:2*k+2]
                aim=cloud.mean(0)+np.sqrt(u)*np.ptp(cloud,axis=0)*.5*np.array([np.cos(v*2*np.pi),np.sin(v*2*np.pi)])
            e['layout'][k][:2]=(base[k,:2]+cloud[np.linalg.norm(cloud-aim,axis=1).argmin()]).round(4).tolist()
        else:
            if calibration.evaluate(17,ep,e,fit)['status']!='pass':continue
            e['evidence']='Systematic drift across the local search. Expand only unstable assets within the independently projected F0 region. Use the same physical coefficients.'
            if e not in out:out.append(e)
    return out

def pool(ep,config,rows,n=18):
    """Pool *initial* poses from disjoint bodies, preserving one height and one material."""
    fit=config['calibration']
    if len({str(sorted(r['environment']['model'].items())) for r in rows})!=1:
        raise ValueError('Mixed material hypotheses')
    fixed=scan(ep)[0]["fixed"]
    out=[]
    best=rows[0]['environment']
    for h in np.linspace(best['table_mm'],best['table_mm']-2.25,n):
        height=round(float(h),4)
        e=deepcopy(best);e['table_mm']=height
        for k in range(3):
            choices=[]
            for r in rows:
                prev=r['environment']
                dz=height-prev['table_mm']
                drift=r['drift_mm'][k]
                margins=[min(w['peak']+dz-fixed['threshold_mm'],fixed['stroke_mm']-w['peak']-dz) for w in r['windows'] if w['k']==k]
                # An observed loss of support dominates speculative contact gains.
                key=(drift>RULES['press_drift_mm'],sum(m<0 for m in margins),sum(max(0.,.1-m)**2 for m in margins)+
                     .12*abs(dz)+.18*drift**2)
                choices.append((key,prev['layout'][k]))
            e['layout'][k]=min(choices,key=lambda a:a[0])[1]
        if calibration.evaluate(17,ep,e,fit)['status']!='pass':continue
        e['evidence']='Combine the lowest-risk observed F0 pose per affected asset under a single support and parameter vector. All interactions must be solved again.'
        out.append(e)
    return out
