from common import *
from arm21 import robot,forward,BASES,fingers21
import cv2 as cv
cv.setNumThreads(1)
views=load(W/'cameras.json')['stations']['se3-labs-yam-3']['cameras']
s=load(J/'station.json')
def rays(px,key='topdown'):
    a=views[key]['views']['left']
    return cv.undistortPoints(np.array(px,dtype='f8').reshape(-1,1,2),np.array(a['K']),np.array(a['distortion'])).reshape(-1,2)
def world(px,z,E):
    A=np.asarray(E['R']);o=np.array(E['eye_mm'])
    v=rays(px);d=np.c_[v,np.ones(len(v))]@A
    return o+d*((z-o[2])/d[:,2])[:,None]
def project(xyz,E):
    p=(np.asarray(xyz)-E['eye_mm'])@np.asarray(E['R']).T
    return cv.projectPoints(p.reshape(-1,3),np.zeros(3),np.zeros(3),np.array(s['topdown_K']),np.array(s['topdown_distortion']))[0].reshape(*p.shape[:-1],2)
def wrist_cal():
    d=np.load(W/'obs.npz');q=d['q'];off=s['offset_m']
    fr,_,tips=robot(q,np.array(BASES)+off)
    T,F=forward(q,off)
    out={}
    for j,k in enumerate(['left','right']):
        M=fr[k+'_camera']
        dep=np.load(W/f'wrist_{k}_depth.npy',mmap_mode='r')
        rgb=np.load(W/f'wrist_{k}_left.npy',mmap_mode='r')
        v,u=np.mgrid[5:355:5,5:635:5]
        xy=rays(np.c_[u.ravel(),v.ravel()],'wrist_'+k);r=np.c_[xy,np.ones(len(xy))]
        p=np.stack([np.min(((np.vstack([x[0] for x in fingers21()[i]])@F[:,i,:3,:3].transpose(0,2,1))+F[:,i,None,:3,3])[:,:,2],axis=1) for i in [j*2,j*2+1]],1)*1e3
        outputs=[]
        for n in range(len(M)):
            if n%3 and T[n,j,2,3]>.08:continue
            z=dep[n,v,u].ravel();im=rgb[n,v,u].reshape(-1,3).astype(float)
            pts=(r*z[:,None])@M[n,:3,:3].T+M[n,:3,3]*1000
            x,y,h=pts.T
            a=(z>75)&(z<650)&(x>10)&(x<1190)&(y>10)&(y<600)&(im.mean(1)>83)&(np.ptp(im,axis=1)<95)&(abs(h)<45)
            if a.sum()<40:continue
            ids=np.where(a)[0]
            A=np.c_[x-T[n,j,0,3]*1e3,y-T[n,j,1,3]*1e3,np.ones(len(h))]
            for m in range(3):
                c=np.linalg.lstsq(A[ids],h[ids],rcond=None)[0]
                err=abs(h-A@c)
                ids=np.where(a&(err<=np.percentile(err[a],70)))[0]
            outputs.append([n,*T[n,j,:3,3]*1e3,*p[n],c[2],*np.degrees(np.arctan(c[:2])),len(ids),np.percentile(err[a],50)])
        h=np.array(outputs)
        out[k]=h
        np.savetxt(META/(k+'_depth.csv'),h,delimiter=',',fmt='%.5f',header='frame,tcp_x,tcp_y,tcp_z,tip0,tip1,desk_bias_mm,tilt_x_deg,tilt_y_deg,pixels,median_resid')
        for n in [[415,455,468,475,500,517,546,565,576,583,607,810,890,920,932,1460,1475,1500,1510,1520,1580,1650,1680],[150,170,185,190,205,220,251,268,275,280,340,355,362,368,375,400,620,680,717,750,1010,1055,1105,1116,1135,1197,1360,1390]][j]:
            i=h[(h[:,0]>=n-3)&(h[:,0]<=n+3)]
            if len(i):print(k,n,'tips',np.round(p[n],1),'desk tilt',np.median(i[:,6:],0).round(2),'corrected',np.round(p[n]-np.median(i[:,6]),1))
if __name__=='__main__':wrist_cal()
