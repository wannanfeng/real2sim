"""Inspect collisions, FK, gripper gap and object motion, at recorded 30Hz points."""
from tubes import *
from arm21 import TRAVEL
def analyze(k):
    f=D/k
    z=np.load(f/'states.npz');s=np.load(f/'substeps.npz')
    p=z['pose'];R=rotation(p)
    x=p[:,:,:3]*1000.
    imp=s['imp']
    bit=np.zeros_like(imp[::8]);bit[1:]=imp[1:].reshape(-1,8,9,9).sum(1)
    tcp=z['tcp']; axes=tcp[:,:,:3,0]
    gap=np.sum((x[:,[4,6]]-x[:,[3,5]])*axes,axis=-1)-5.26
    qs=z['q'][:,[6,13]]*TRAVEL*2000
    print('===',k,'peak tip',x[:,1:3,2].max(0).round(1),'settling mm',((s['settle'][-1,:3,:3]-s['settle'][0,:3,:3])*1e3).round(2))
    for i in range(3):
        print(OBJECTS[i],end=' ')
        for j in range(i+1,9):
            any0=np.flatnonzero(imp[:,i,j]>1.e-6)
            if len(any0):print(NAMES[j],(any0[[0,-1]]/8.).tolist(),round(imp[:,i,j].max(),4),end=' | ')
        print()
    return x,R,tcp,gap,qs,bit
def rows(k,frames,i=1,s=1):
    x,R,tcp,gap,qs,bit=analyze(k)
    for f in frames:
        if f>=len(x):continue
        if i!=0:
            tip=x[f,i];cap=tip+98.5*R[f,i,:,2]
            a=R[f,i,:,2]
            t=tcp[f,s];c=(cap-1000.*t[:3,3])@t[:3,:3]
            print(' '.join([str(f),'gr',str(np.round([qs[f,s],gap[f,s]],1)),'tip',str(tip.round(1)),'axis',str(a.round(2)),'cap local',str(c.round(2)),'axis local',str((a@t[:3,:3]).round(2)), 'imp',str((bit[f,i]*1e3).round(2))]))
        else:
            print(f,x[f,i].round(1),np.rad2deg(np.arctan2(R[f,i,1,0],R[f,i,0,0])).round(1),(bit[f,i]*1e3).round(2))
if __name__=='__main__':
    rows(sys.argv[1],list(map(int,sys.argv[4:])),int(sys.argv[2]),int(sys.argv[3]))
