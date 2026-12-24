"""Align measured joint-space observations to independently logged solver contacts."""
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from experiments.io import plain
from v11 import strict
from v12.tracking import groups,names
from v15 import windows
from .flight import replay

def first(signal,hz):
    ticks=np.flatnonzero(signal>1e-6)
    return float(ticks[0]*30/hz) if len(ticks) else None

def pose_delta(a,b):
    angle=Rotation.from_quat(a[3:]).inv()*Rotation.from_quat(b[3:])
    return dict(shift_mm=float(np.linalg.norm(b[:3]-a[:3])*1000),rise_mm=float((b[2]-a[2])*1000),
                rotation_deg=float(np.rad2deg(angle.magnitude())))

def examine(task,ep,run,review):
    plan=replay(task,ep)
    with np.load(run/'states.npz',allow_pickle=False) as f:
        if not np.array_equal(f['q'],plan.q):raise ValueError('A different robot trace entered the contact log')
        states=f['pose'].astype(float)
    # The transfer logger stores frame-integrated forces separately. Only the
    # primary interaction witnesses may be used to claim simultaneous loading.
    file=run/'hits.npz'
    with np.load(file if file.exists() else run/'substeps.npz',allow_pickle=False) as z:
        impulses=z['imp']
    sub=1 if file.exists() else strict.STEPS[task]
    n=strict.BODIES[task]+2
    if impulses.shape!=((len(plan.q)-1)*sub+1,n,n) or not np.isfinite(impulses).all():
        raise ValueError('Unexpected contact clock')
    bodies=groups(task)
    actors={a:bodies[a] for a in ('left_0','left_1','right_0','right_1','robot_shell')}
    table={}
    for obj in names(task):
        a=impulses[:,bodies[obj]].sum(axis=1)
        table[obj]={arm:a[:,ids].sum(1) for arm,ids in actors.items()}
    gates=review['gates']['interaction']['rows']
    result=[]
    for w,r in zip(windows.events(task,ep),plan.events,strict=True):
        record=next(row for row in gates if row['stage']==w.name)
        item=record['object']
        index=bodies[item][0]
        event=record['metrics']
        acq=event.get('acquisition',{})
        carry=event.get('hold',event.get('carry',{}))
        load=r['load']
        end=w.release[-1]
        start=max(0,r['onset']-10)
        span=slice(start*sub,end*sub+1)
        prefix='right_' if w.arm else 'left_'
        ticks=[np.flatnonzero(table[item][prefix+str(i)][span]>1e-6) for i in range(2)]
        touched=[float(start+ix[0]/sub) if len(ix) else None for ix in ticks]
        pre=int(min((f for f in touched if f is not None),default=load))
        peers={}
        for obj,signals in table.items():
            for k,x in signals.items():
                part=x[span]
                f=first(part,30*sub)
                if f is not None:
                    peers.setdefault(obj,{})[k]=dict(first_frame=start+f,impulse_Ns=float(part.sum()))
        tip=plan.channels[w.arm]['tip_mm']
        held=w.carry or w.close
        a,b=held
        v=states[:,index]
        dual=acq.get('first_dual_frame')
        result.append(dict(stage=w.name,object=item,arm=w.arm,outcome=record['status'],reason=record['reason'],
            signal=r['signal'],load_frame=load,arrest_frame=r['arrest'],onset_frame=r['onset'],
            tip_at_load_mm=r['tip_mm'],gripper_gap_at_load_mm=r['measured_gap_mm'],
            arm_rotation_deg=r['yaw_free_rotation_deg'],arm_path_mm=r['arm_travel_mm'],
            first_finger_frames=touched,first_bilateral_frame=dual,
            lag_frames=None if dual is None else dual-load,
            hold_fraction=carry.get('dual_fraction'),opposed_fraction=carry.get('opposed_fraction'),
            movement_before_touch=pose_delta(v[0],v[pre]),movement_through_load=pose_delta(v[0],v[load]),
            peak_rise_mm=float(1000*(v[load:b+1,2].max()-v[load,2])),
            tip_peak_rise_mm=float(tip[load:b+1,2].max()-tip[load,2]),
            position_at_release_mm=(v[end,:3]*1000.).tolist(),contacts=peers))
    return plain(dict(source=plan.source,ordinary_contact_rate_hz=sub*30,events=result,
        note='Load is estimated from aperture slowdown and effort. Finger frames cover any member. Bilateral timing requires a logged target-part witness. Robot shell contacts are aggregated across links.'))
