from measure import *
q=np.load(D/'obs.npz')['q']
R=robot(q,np.array(BASES)+off)[0]
for side,inds in [('left',[0,60,280,355,380,400,420,425,440,520,556,577,600,750]),('right',[0,60,74,90,100,111,120,130,145,162,195,220,233,280,615,647,665,680,700,715,725,740,781,828,880,919,960])]:
 dep=array('wrist_'+side+'_depth')
 v,u=np.mgrid[5:351:3,5:631:3]
 ra=rays('wrist_'+side,np.c_[u.ravel(),v.ravel()])
 print(side)
 for n in inds:
    M=R[side+'_camera'][n]
    pts=M[:3,3]*1e3+(ra@M[:3,:3].T)*dep[n,v,u].reshape(-1,1)
    z=pts[:,2]
    f=(pts[:,0]>20)&(pts[:,0]<1180)&(pts[:,1]>5)&(pts[:,1]<605)&(np.abs(z)<80)
    h,x=np.histogram(z[f],bins=np.arange(-80,81,2));i=h.argmax()
    z0=x[i]+1
    good=f&(np.abs(z-z0)<10)
    if not good.any():continue
    fit=np.linalg.lstsq(np.c_[pts[good,:2]-pts[good,:2].mean(0),np.ones(good.sum())],z[good],rcond=None)[0]
    print(n,dep[n,176,320],np.round(M[:3,3]*1000).astype(int),len(z[f]),np.round(np.percentile(z[good],[5,50,95]),1),fit.round(3),pts[good,:2].mean(0).astype(int))
A,o=extr()
v,u=np.mgrid[157:340:2,150:475:2];r=rays('topdown',np.c_[u.ravel(),v.ravel()]);dep=array('topdown_depth')
for n in [0,60,125,170,245,360,660,875,980]:
 pts=o+(r@A)*dep[n,v,u].reshape(-1,1);z=pts[:,2]
 print('top',n,np.round(np.percentile(z,[5,20,50,80,90,95,99]),1))
 if n==0: print(dep[n,112:138,420:445])
