"""Estimate a single per-arm angular zero calibration from static table RGBD. No physics scores used."""
from observations import *
from station import fk
from arm21 import BASES,YAW21,basis
from scipy.signal import find_peaks
prior=np.array([[.046,-.051,-.00931],[-.054,-.053,-.0047]])
def station_fk(q0,j,beta):
    q1=q0.copy();q1[:,j*7:j*7+6]+=np.deg2rad(beta[:6])
    x=fk(q1)[:,j]
    R=basis(YAW21[j])
    x[:,:3,:3]=R@x[:,:3,:3]
    x[:,:3,3]=(x[:,:3,3]-BASES[j])@R.T+BASES[j]+prior[j]+beta[6:9]*.001
    return x
def peak_scene(s,f):
    p,c,d=cloud(s,f,(24,20,617,245),15)
    red,green,blue=c.T
    M=ts[s][f];w=M[:3,3]*1000.+p@M[:3,:3].T
    sel=(d>39)&(c.min(1)>70)&(c.max(1)<1.6*c.min(1))&(w[:,0]>40)&(w[:,0]<1160)&(w[:,1]>25)&(w[:,1]<580)&(abs(w[:,2])<46)
    if sel.sum()<85:return
    # robust plane to remove specularities, exterior, shadows and tubes
    x=least_squares(lambda x:w[sel,:]@np.r_[x[:2],1]+x[2],np.zeros(3),loss='soft_l1',f_scale=1.5).x
    good=sel & (abs(w@np.r_[x[:2],1]+x[2])<3.5)
    if good.sum()<65 or good.sum()<sel.sum()*.52:return
    ps=p[good];pts=np.vstack([ps.mean(0),ps[np.argmin(ps[:,0])],ps[np.argmax(ps[:,0])]])
    return pts
def fit_arm(s,j):
    idxs,pt=[],[]
    for f in range(2,len(q)-3,7):
        if np.linalg.norm(q[f+1,j*7:j*7+6]-q[f-1,j*7:j*7+6])>.055:continue
        a=peak_scene(s,f)
        if a is not None:idxs.append(f);pt.append(a)
    idxs=np.array(idxs);pt=np.stack(pt)
    print(s,'samples',len(idxs))
    # Mid-cap landmarks in approach, from RGB-D, difference in O(5mm) compared to nominal radius.
    anchor=[(0,[548,450,18],[552,453,20]),(900,[66,343,40],[82,333,31]),(915,[63,342,31],[82,333,30])] if j==0 else [(0,[506,479,8],[552,453,23]),(40,[520,459,27],[552,453,30]),(120,[525,454,41],[552,453,31]),(150,[525,455,38],[552,453,31])]
    # Full-resolution tube shape and camera intrinsics used for closed-finger local observations.
    a=np.array([v[0]for v in anchor])
    u=np.array([ts[s][f,:3,:3].T@(p-ts[s][f,:3,3]*1e3)for f,p,_ in anchor])
    y=np.array([r for _,_,r in anchor])
    def evalx(x):
        t=station_fk(q[idxs],j,x)
        z=pt@t[:,2,:3,None]+t[:,2,None,3,None]*1000.
        t=station_fk(q[a],j,x)
        c=(t[:,:3,:3]@u[:,:,None])[...,0]+t[:,:3,3]*1e3-y
        return z[...,0],c
    def errors(x):
        z,c=evalx(x);return np.r_[z[::2].ravel()/5,c.ravel()/3,x/np.r_[.8,1,1,1,1,1,4,4,6]]
    sol=least_squares(errors,np.zeros(9),loss='soft_l1',f_scale=1.5)
    print('opt',sol.x.round(3))
    for x in [np.zeros(9),sol.x]:
        z,c=evalx(x)
        print('held table abs Z mm',np.percentile(abs(z[1::2]),[25,50,75,95]).round(2),'cap residual xyz',c.round(1))
    print('held',list(zip(idxs[1::2],evalx(np.zeros(9))[0][1::2,0].round(1),evalx(sol.x)[0][1::2,0].round(1))))
    t=station_fk(q,j,sol.x); frames=[0,150,164,520,605,650,746,850,915,930,1024,1195]
    for f in frames:print(f,(ts[s][f,:3,3]*1e3).round(1),((t[f,:3,3]-ts[s][f,:3,3])*1e3).round(1), (t[f,:3,3]*1e3).round(1))
    return sol.x
if __name__=='__main__':
 for j,s in enumerate(['left','right']):fit_arm(s,j)
