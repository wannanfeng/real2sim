"""Localize time-step sensitivity by persistent object on frozen calibration traces."""
import argparse,csv
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from experiments.io import sha,load
from v13.solver import groups
from tools.v15_review import extract,check

def residuals(x,y,ids,limits):
    if x.shape!=y.shape or x.ndim!=3 or not len(x) or x.shape[2]!=7:
        raise ValueError('Different physical clocks or invalid transform shape')
    a,b=x[:,ids].astype(float),y[:,ids].astype(float)
    if not np.isfinite(a).all() or not np.isfinite(b).all():raise ValueError('Invalid physics sample')
    mm=np.linalg.norm(a[:,:,:3]-b[:,:,:3],axis=-1)*1000.
    qa,qb=[Rotation.from_quat(z[:,:,3:].reshape(-1,4)) for z in (a,b)]
    deg=np.degrees((qa*qb.inv()).magnitude()).reshape(mm.shape)
    bad=(mm>limits['position_peak_mm'])|(deg>limits['angle_peak_deg'])
    first=np.flatnonzero(bad.any(axis=1))
    return mm,deg,int(first[0]) if first.size else None

def rows(root):
    verified=extract(root)
    summary=load(root/'summary.json')
    task=verified['task']
    objects=groups(task)
    for trial in summary['rows']:
        check(trial['split']=='calibration','Calibration-only diagnostic')
        receipt=root/'receipts'/(trial['run']+'-probe.json')
        check(sha(receipt)==trial['simulation']['probe'],'Changed numerical receipt')
        traces=load(receipt)['response']['traces']
        folder=root/'diagnostics'/trial['run']
        review=root/'reviews'/trial['id']
        report=load(review/'probe.json')
        items=load(review/'quality.json')['gates']['tracking']['rows']
        def samples(rate):
            factor,remain=divmod(rate,report['same_clock']['hz'])
            check(factor>=1 and not remain,'Unsupported solver rate')
            file=folder/f'x{factor}.npz'
            check(sha(file)==traces[file.name],'Changed numerical trace')
            with np.load(file,allow_pickle=False) as z:
                check(int(z['hz'])==rate,'Wrong integration rate')
                return z['pose']
        for probe in report['convergence']:
            hz=probe['reference_hz']
            factor,remain=divmod(probe['hz'],hz)
            check(not remain and factor>1,'Incompatible substeps')
            x,y=samples(hz),samples(probe['hz'])[::factor]
            for name,measure in probe['objects'].items():
                mm,deg,first=residuals(x,y,objects[name],report['limits'])
                for observed,key in [(mm.max(),'position_peak_mm'),(deg.max(),'angle_peak_deg')]:
                    check(np.isclose(observed,measure[key],rtol=0,atol=1e-7),'Numerical trace mismatch')
                start=None if first is None else first/hz
                frame=None if first is None else first*30//hz
                active=[r['stage'] for r in items if r['object']==name and frame is not None and r['start']<=frame<=r['end']]
                yield dict(task=task,episode=trial['episode'],trial=trial['id'],object=name,
                         selected=trial['id'] in summary['selected'][trial['owner']],
                         reference_hz=hz,fine_hz=probe['hz'],status=measure['status'],
                         first_peak_limit_s=start,preceding_frame=frame,stage=' | '.join(active),
                         position_peak_mm=float(mm.max()),position_peak_s=int(mm.max(axis=1).argmax())/hz,
                         angle_peak_deg=float(deg.max()),angle_peak_s=int(deg.max(axis=1).argmax())/hz)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('studies',nargs='+',type=Path)
    p.add_argument('--out',required=True,type=Path)
    args=p.parse_args()
    data=[item for root in args.studies for item in rows(root)]
    with args.out.open('x',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)
    print('Validated object comparisons',len(data))
