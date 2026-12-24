"""Robot-only LED association after Task 03 fit21. Static extrinsics use a disjoint fit/check split."""
from register import *
from scipy.ndimage import label,center_of_mass
q,F,T=tool_data()
top=np.load(W/'topdown_left.npy',mmap_mode='r')
for j,s in enumerate(['left','right']):
 p=F[s+'_link3'][:,:3,3]*1e3+F[s+'_link3'][:,:3,:3]@load(HERE/'led.json')
 u=project(p,E);obs=[]
 for k in range(0,len(q),3):
    i,l=np.rint(u[k]).astype(int)
    if i<=22 or i>616 or l<=23 or l>356:continue
    r,g,b=top[k,l-20:l+21,i-20:i+21].astype(int).transpose(2,0,1)
    a,n=label((g-r>=30)&(g-b>=5)&(g>=100))
    if n:
        z=max(range(1,n+1),key=lambda x:np.count_nonzero(a==x))
        if np.count_nonzero(a==z)<3:continue
        y,x=center_of_mass(a==z)
        obs.append([k,i+x-20,l+y-20])
 a=np.array(obs);idx=a[:,0].astype(int);dp=np.gradient(p,axis=0)
 def err(x):
    d=p[idx]+x[4]*dp[idx];base=np.array(BASES[j])*1000.+[[46,-51,-9.31],[-54,-53,-4.7]][j]
    c=base+(d-base)@Rot.from_euler('z',x[3],degrees=True).as_matrix().T+x[:3]
    return project(c,E)-a[:,1:]
 res=least_squares(lambda x:np.r_[err(x)[::2].ravel(),x/[10.,10.,10.,2.,2.]],np.zeros(5),loss='cauchy',f_scale=1.5)
 print(s,len(a),res.x,'p50 p95 nominal and fit',np.percentile(np.linalg.norm(err([0,0,0,0,-.64])[1::2],axis=1),[50,95]),np.percentile(np.linalg.norm(err(res.x)[1::2],axis=1),[50,95]))
