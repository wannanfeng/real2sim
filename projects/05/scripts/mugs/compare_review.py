"""Measurements in the feedback windows. No simulated object trajectory is used by the simulator."""
from common import *
from metrics_review import cycles,ph
from review_contact import stats
from evaluate import writecsv,comparison
from scipy.signal import find_peaks
from threading05 import threading
import sys
P=ROOT/'prior/final'
def observations():
    z=np.load(D/'optical.npz')
    peg=z['peg'][1,:,0];grain=z['grain'][0,:,0];foot=z['foot'][1,:,1]
    ref=np.full((984,3),np.nan);ref[300:761,0]=peg
    ref[505:605,1]=grain-np.median(grain[:25])
    ref[580:760,2]=foot-np.median(foot[130:])
    return ref
def act(ref):
    angle=ref[:,0];base=np.median(angle[500:530]);n=533+np.argmin(angle[533:550])
    peak=angle[n];last=np.median(angle[575:621]);ids=np.where(abs(angle[530:550]-base)>2)[0]
    first=None if not len(ids)else int(530+ids[0])
    vv=ref[:,2]
    c=cycles(vv);ps=c[:,0].astype(int);ns=c[:,1].astype(int)
    k=find_peaks(vv[580:700],distance=17,prominence=2)[0]+580
    return dict(pre_angle=base,min_angle=peak,after_angle=last,turn_deg=peak-base,recovery_deg=last-peak,
        first_gt2=first,extreme_frame=int(n),peaks=ps,troughs=ns,span_px=c[:,2],period_frames=np.diff(ps),
        residual_px=np.ptp(vv[710:760]),prominent_peaks=k)
def diag(f):
    raw=stats(f)
    sub=np.load(f/'substeps.npz');p=sub['pose'];x=raw[::16]
    v=x[:,6]-np.median(x[710:760,6])
    # Compare image-plane swing, in addition to the true peg-relative angle.
    y=np.c_[x[:,1],x[:,1]-np.median(x[500:530,1]),v]
    meas=act(observations());z=act(y)
    first=z['first_gt2']
    z.update(rack_pass=bool(first is not None and abs(first-meas['first_gt2'])<=4 and abs(z['turn_deg']-meas['turn_deg'])<=5 and abs(z['recovery_deg']-meas['recovery_deg'])<=5),
      swing_pass=bool((abs(z['peaks'][:3]-meas['peaks'][:3])<=4).all()and ((z['period_frames'][:2]>=22)&(z['period_frames'][:2]<=31)).all()
          and (abs(z['span_px'][:3]-meas['span_px'][:3])<=np.maximum(4,meas['span_px'][:3]*.30)).all()and z['residual_px']<=3),
      alpha_span_deg=np.array([np.ptp(raw[16*a:16*d+1,2])for a,b,c,d in ph]),
      image_v_rmse=np.mean((observations()[580:700,2]-v[580:700])**2)**.5,
      yaw_rmse=np.mean((observations()[500:620,0]-x[500:620,1])**2)**.5,
      min_turn_substep=int(np.argmin(raw[533*16:550*16,1])+533*16)/16.,
      max_disk_shift_mm=np.linalg.norm(x[500:620,0:1]*0+(p[500*16:620*16:16,0,:2]-p[500*16,0,:2])*1000,axis=1).max())
    pts=sub['points'];parts=load(f/'config.json')['parts'];a,b=np.asarray([s[0]for s in parts])[pts[:,1:3].astype(int)].T
    key=np.asarray([s[1]for s in parts]);names=np.where(a==0,key[pts[:,1].astype(int)],key[pts[:,2].astype(int)])
    mask=(np.minimum(a,b)==0)&(np.maximum(a,b)==1)
    for name,sel in [('peg1',mask&(names=='peg_1')),('post',mask&(names=='post')),('base',mask&(names=='base')),
                     ('touch_again',(np.minimum(a,b)==1)&(np.maximum(a,b)==4)&(pts[:,0]>=580*16))]:
        d=pts[sel];z[name]=[float(d[0,0]/16.),float(d[-1,0]/16.),float(d[:,3].sum())]if len(d)else []
    return z,y,raw
def summary(f,write=True):
    real=observations();before,b0,old=diag(P);after,b1,new=diag(f)
    first=act(real)
    delta=real[505:605,0]-first['pre_angle']-real[505:605,1]
    z=dict(real=first,prior=before,review=after,wood_post_abs_med_p95=np.percentile(abs(delta),[50,95]),
            wood_peg_corr=np.corrcoef(real[505:605,0],real[505:605,1])[0,1])
    if write:
        arr=np.c_[np.arange(500,760),real[500:760],b0[500:760],b1[500:760],old[500*16:760*16:16,2],new[500*16:760*16:16,2]]
        np.savetxt(f/'feedback.csv',arr,delimiter=',',fmt='%.5f',header='frame,real_peg_deg,real_wood_delta_deg,real_spot_v_px,old_peg_deg,old_delta_deg,old_foot_v_px,new_peg_deg,new_delta_deg,new_foot_v_px,old_peg_swing_deg,new_peg_swing_deg',comments='')
        z['delta_from_prior']=comparison(np.load(f/'states.npz'),np.load(P/'states.npz'))
        np.savez_compressed(f/'review_substeps.npz',previous=old,updated=new,columns='frame rack_yaw_deg swing_deg image_axis_deg cup_tilt_proxy foot_u foot_v rim_u rim_v depth_mm')
        dump(f/'feedback.json',z)
    return z
if __name__=='__main__':
    for k in sys.argv[1:]:
        f=Path(k)if Path(k).is_dir()else ROOT/'outputs'/k
        if not (f/'config.json').exists():continue
        z=summary(f,write=True)
        for j in ['real','prior','review']:
            d=z[j];print(k,j,d['first_gt2'],np.round([d['turn_deg'],d['recovery_deg']],2),d['peaks'],np.round(d['span_px'],2),d.get('rack_pass'),d.get('swing_pass'))
