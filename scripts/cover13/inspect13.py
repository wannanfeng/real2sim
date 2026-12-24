from base13 import *
A=[(0,0,85,204),(1,1,234,393),(2,1,408,544),(0,0,620,761),(1,1,776,934),(2,1,950,1075)]
def inspect(folder,step=0,which=range(6)):
 z=np.load(folder/'substeps.npz');p=z['pose'];imp=z['imp']
 T=np.load(folder/'states.npz')['tcp']
 R=rotation(p);xyz=p[:,:,:3]*1000
 tilt=np.degrees(np.arccos(np.clip(R[:,:,2,2],-1,1)))
 h=xyz[:,:3,2]-39.5*np.sin(np.deg2rad(tilt[:,:3]))
 def ext(a):
    ok=np.flatnonzero(a);return (ok[0]/8,ok[-1]/8,round(len(ok)/8,2)) if len(ok) else ()
 for k in which:
    i,j,a,b=A[k];idx=slice(a*8,b*8);L=6+2*j;pair=imp[:,i,L:L+2]>1e-6
    if a>=len(T):continue
    e=min(b-1,len(T)-1)
    fc=ext(np.logical_and(pair.all(1),(np.arange(len(p))>=a*8)&(np.arange(len(p))<b*8)))
    print(k,'grip',fc,'h','%.2f'%h[idx,i].max(),'tilt','%.2f'%tilt[idx,i].max(),'exit',xyz[e*8,i].round(1), 'block offset',round(np.linalg.norm(xyz[e*8,i,:2]-xyz[e*8,i+3,:2]),2), 'contacts',np.where(imp[idx,i].max(0)>1e-5)[0].tolist())
    if step:
     for n in range(a,e+1,step):
      t=n*8
      diff=R[t,i].T
      rel=T[n,j,:3,:3].T@((xyz[t,i]+R[t,i,:,2]*95)-T[n,j,:3,3]*1000)
      print(n,'c',xyz[t,i].round(1),'tilt',round(tilt[t,i],1),'rel',rel.round(1),'lr',imp[t-7:t+1,i,L:L+2].sum(0).round(4),'table',round(imp[t-7:t+1,i,10].sum(),4))
if __name__=='__main__':inspect(D/sys.argv[1],int(sys.argv[2])if len(sys.argv)>2 else 0,[int(x)for x in sys.argv[3:]]or range(6))
