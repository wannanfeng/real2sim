"""Sparse depth and color observations. All measurements live outside the physics engine."""
from register import *
def cloud(side,f,rect,step=3):
    x0,y0,x1,y1=rect
    v,u=np.mgrid[y0:y1:step,x0:x1:step]
    d=np.load(W/('wrist_'+side+'_depth.npy'),mmap_mode='r')[f,v,u].astype(float).ravel()
    c=np.load(W/('wrist_'+side+'_left.npy'),mmap_mode='r')[f,v,u].astype(float).reshape(-1,3)
    p=ray('wrist_'+side,np.c_[u.ravel(),v.ravel()])*d[:,None]
    M=np.linalg.inv(ts[side][0])@fr[side+'_camera'][0]
    pts=M[:3,3]*1000.+p@M[:3,:3].T
    return pts,c,d
q,fr,ts=tool_data()
def capmeasurement(side,f,start,rect):
    pts,c,d=cloud(side,f,rect)
    r,g,b=c.T
    mask=(r-g>58)&(r-b>80)&(r>90)&(d>30)&(d<195)
    a=pts[mask];v=pts[(~mask)&(d>30)&(d<180)]
    def fit(x,detail=False):
        t=np.deg2rad(x[3]);axis=np.r_[0,np.cos(t),np.sin(t)]
        def arr(p):
            delta=p-x[:3]
            l=delta@axis
            return l,np.linalg.norm(delta-l[:,None]*axis,axis=1)
        h,rad=arr(a);h2,r2=arr(v)
        # cap side/face signed approximation, robust against occlusion and glove returns
        e=np.maximum(abs(h)-6.5,rad-17.4)
        inlier=(h2<-10)&(h2>-80)&(abs(v[:,0])<12)
        e2=np.clip(h2+10,-2,0)*np.clip(-h2-80,-2,0)/4*(r2-15.03)
        e2[abs(v[:,0])>13]=0
        return np.r_[e,.6*e2,x[0]*8]
    z=least_squares(fit,np.asarray(start,float),loss='cauchy',f_scale=1.5,max_nfev=140)
    x=z.x;t=np.deg2rad(x[3]);axis=np.r_[0,np.cos(t),np.sin(t)]
    M=ts[side][f];R=M[:3,:3]
    print(side,f,len(a),'init',start,'cap',x.round(1),'med abs',np.median(abs(z.fun[:len(a)])).round(1),
        'world',(R@x[:3]+M[:3,3]*1e3).round(1),'axis',(R@axis).round(2))
    return x
if __name__=='__main__':
 for f in [166,240,351,515,520,750,780,840,1024,1060,1160]:
    start=[0,9,0,-45] if f<600 else ([0,0,-16,-80]if f<1000 else [0,4,-8,-60])
    rect=[273,63,358,360] if f<1100 else [293,150,375,360]
    capmeasurement('right',f,start,rect)
 for f in [518,525,550,630,740,749,931,942,1024]:
    start=[0,7,52,78] if f<900 else [0,-54,-5,185]
    rect=[278,115,373,351] if f<900 else [272,19,365,284]
    capmeasurement('left',f,start,rect)
