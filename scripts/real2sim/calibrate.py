"""Measure the first frame and terminal motion, independent of any simulated pose."""
from common import *
from arm21 import robot,forward,BASES,fingers21
from scipy.signal import find_peaks
import cv2 as cv
cv.setNumThreads(1)
def world(px,z):
    s=load(J/'station.json');p=s['desk_cameras']['C']
    A=np.array(p['world_to_camera_R']);o=-A.T@p['world_to_camera_t_mm']
    v=cv.undistortPoints(np.array(px,dtype='f8').reshape(-1,1,2),np.array(s['topdown_K']),np.array(s['topdown_distortion'])).reshape(-1,2)
    d=np.c_[v,np.ones(len(v))]@A
    return o+d*((z-o[2])/d[:,2])[:,None]
def wrist_xyz(q,offset,side,n,depth):
    M=robot(q[n:n+1],np.array(BASES)+offset)[0][side+'_camera'][0]
    camera=load(J/'cameras.json')['stations']['se3-labs-yam-3']['cameras']['wrist_'+side]['views']['left']
    v,u=np.mgrid[8:350:3,10:630:3];m=(u<109)|(u>520)|((v<64)&((u<206)|(u>460)))
    xy=np.c_[u[m],v[m]].astype('f8')
    rays=cv.undistortPoints(xy[:,None],np.array(camera['K']),np.array(camera['distortion'])).reshape(-1,2)
    pts=M[:3,3]*1e3+(np.c_[rays,np.ones(len(rays))]@M[:3,:3].T)*depth[n,v[m],u[m],None]
    z=pts[:,2]
    return float(np.median(z[(z>-18)&(z<24)]))
def tips(q,offset):
    _,F=forward(q,offset);xyz=[]
    for j,shapes in enumerate(fingers21()):
        v=np.vstack([p[0] for p in shapes])
        points=v@F[:,j,:3,:3].transpose(0,2,1)+F[:,j,None,:3,3]
        xyz.append(points[np.arange(len(q)),np.argmin(points[:,:,2],axis=1)]*1e3)
    xyz=np.stack(xyz,axis=1).reshape(len(q),2,2,3)
    return np.take_along_axis(xyz,np.argmin(xyz[:,:,:,2],2)[:,:,None,None],2)[:,:,0]
def calibrate():
    # Dark button footprints and colored domes at the initial alignment.
    top=np.load(W/'topdown_left.npy',mmap_mode='r')[0];circles=[]
    for u,v in [(244,222),(317,222),(388,222)]:
        roi=top[v-21:v+23,u-21:u+21].astype(float)
        y,x=np.where((roi[:,:,1]-roi[:,:,0]>6)|(roi.mean(2)<81))
        good=(x-21)**2+(y-21)**2<=18**2
        (cx,cy),rad=cv.minEnclosingCircle(np.c_[x[good],y[good]].astype('f4'))
        assert 11<rad<19
        circles.append([cx+u-21,cy+v-21,rad])
    xy=world(np.array(circles)[:,:2],23)
    marks=world([[248,181],[314,177]],3)
    start=np.array([[round(v[0],1),round(v[1],1),.4,0.] for v in np.vstack([xy,marks])])
    prior=np.array([[.046,-.051,0],[-.054,-.053,0]])
    data=np.load(W/'obs.npz');q=data['q'];p=tips(q,prior);raw=np.load(W/'raw.npz')
    features=[];dz=[]
    for j,side in enumerate(['left','right']):
        t=raw[side+'_timestamp']*30;load0=raw[side+'_effort'][:,1]-raw[side+'_effort'][:,2]
        windows=find_peaks(-p[:,j,2],distance=13,prominence=4)[0]
        Z=[];dep=np.load(W/f'wrist_{side}_depth.npy',mmap_mode='r')
        for n in windows:
            if p[n,j,2]>60:continue
            anchor=int(np.argmin(np.linalg.norm(xy[:,:2]-p[n,j,:2],axis=1)))
            z=np.array([wrist_xyz(q,prior,side,k,dep)for k in range(n-2,n+3)]);Z.extend(z)
            ix=np.flatnonzero((t>=n-8)&(t<=n+8))
            peak=ix[np.argmax(load0[ix])]
            features.append(dict(side=j,button=anchor,tip_frame=n,peak_frame=t[peak],min_tip_mm=p[n,j],desk_mm=np.median(z),effort_proxy=load0[peak],load_increase=load0[peak]-np.median(load0[(t>=n-13)&(t<n-8)])))
        dz.append(round(float(np.median(Z)),2))
    features.sort(key=lambda x:x['tip_frame'])
    assert [r['button'] for r in features]==[1,1,2,0,2]
    dump(J/'layout.json',start);dump(D/'alignment.json',dict(footprints_px=circles,button_xyz_mm=xy,number_centers_mm=marks,measured_press_windows=features,desk_bias_mm=dz,prior_m=prior))
    print(start);print(features);print(dz)
if __name__=='__main__':calibrate()
