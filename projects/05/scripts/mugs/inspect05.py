from common import *
from threading05 import threading
import sys
def runs(y):
    ix=np.where(y)[0]
    if len(ix)==0:return []
    chunks=np.split(ix,np.where(np.diff(ix)>1)[0]+1)
    return [(round(sel[0]/16,3),round(sel[-1]/16,3))for sel in chunks if len(sel)>1][:10]
def inspect(name):
    f=ROOT/'outputs'/name
    z=np.load(f/'states.npz');p=z['pose'];T=z['tcp'];a=z['q'];r=matrices(p)
    z1=np.load(f/'substeps.npz');w=z1['imp'];pr=z1['pose']
    tau=np.degrees(np.arccos(np.clip(r[:,:3,2,2],-1,1)))
    yaw=np.mod(np.degrees(np.arctan2(r[:,:3,1,0],r[:,:3,0,0])),360.)
    base=load(f/'config.json')
    print('\n',name,'length',len(p),'sec',round(base['elapsed_s'],2))
    for j in range(3):
        side=[1,0,1][j];pad=3+2*side
        g=np.all(w[:,j,pad:pad+2]>1e-7,axis=1)
        print('obj',j,'grip',runs(g),'n',g.sum(),'min z',round(1e3*p[:,j,2].min(),2),'max z',round(1e3*p[:,j,2].max(),2),'max tilt',round(tau[:,j].max(),2))
        if j:
            u=threading(pr,j)
            for k,mask in enumerate(u['threaded'].T):
                if mask.any():print('peg',k+1,runs(mask),mask.sum())
        g0=(w[:,j,pad:pad+2]>1e-7).any(1)
        if g0.any(): print('any',runs(g0))
        frames=[[0,105,115,120,123,126,130,140,153,166,180,199,215,225,230,238,256,284,345,500,650,820,983],
              [380,402,410,416,420,424,426,430,436,442,468,482,510,537,546,560,568,573,579,585,595,615,650,980],
              [650,688,701,709,718,725,729,732,735,741,750,768,801,824,855,875,886,897,910,925,950,983]][j]
        if len(sys.argv)>=3 and sys.argv[2].isdecimal() and j!=int(sys.argv[2]):continue
        first=np.where(g0)[0]; first=first[0]/16 if len(first) else np.inf
        for n in frames:
            if n>=len(p) or n<first-18:continue
            d=(p[n,pad+1,:3]-p[n,pad,:3])*1000
            gap=d@T[n,side,:3,0]-5.3378
            print(n,' '.join(str(round(val,1))for val in [*p[n,j,:3]*1e3,tau[n,j],yaw[n,j]]),'gap',round(gap,2),
              'J',np.round(w[n*16:(n+1)*16,j,pad:pad+2].sum(0)*30,2))
if __name__=='__main__':inspect(sys.argv[1])
