from common import *
from scipy.spatial import ConvexHull
import ctypes,subprocess,tempfile
def dedup(v):
    v=v/np.maximum(np.linalg.norm(v,axis=1)[:,None],1.e-15)
    v*=np.sign(v[np.arange(len(v)),np.argmax(abs(v),1)])[:,None]
    return v[np.unique(v.round(7),axis=0,return_index=True)[1]]
def audit(folder,cooked):
    c=load(cooked);n=14;info=[];data=[]
    for k,row in c.items():
        j=int(k.split('/')[3][1:])
        for v in row['vertices_mm']:
            v=np.array(v);h=ConvexHull(v);f=h.simplices
            normals=dedup(h.equations[:,:3]);edges=dedup((v[f]-v[np.roll(f,1,axis=1)]).reshape(-1,3))
            info.append([j,len(v),len(normals),len(edges)]);data.extend([v,normals,edges])
    a=np.load(folder/'substeps.npz');p=a['pose'];R=rotation(p);xyz=p[:,:,:3].astype(float)*1000
    # Full record across all toy-to-toy and toy-to-finger pairs. Filter own finger pair, table and shell.
    pairs=np.ones((len(p),n,n),dtype='u1');pairs[:,10:,10:]=0
    depths=np.zeros_like(pairs,dtype='f4')
    arrays=[np.ascontiguousarray(np.array(info),dtype='i4'),np.ascontiguousarray(np.vstack(data)),np.ascontiguousarray(xyz),np.ascontiguousarray(R),pairs,depths]
    with tempfile.TemporaryDirectory(dir=ROOT/'tmp') as tmp:
        path=Path(tmp)/'sat.so'
        subprocess.run(['g++','-std=c++17','-O3','-fPIC','-shared',str(J/'sat.cpp'),'-o',str(path)],check=True)
        fn=ctypes.CDLL(str(path)).check;fn.restype=None;fn.argtypes=[ctypes.c_int]*3+[ctypes.c_void_p]*6
        fn(len(p),n,len(info),*[x.ctypes.data for x in arrays])
    np.savez_compressed(folder/'sat.npz',depth_mm=depths)
    summary={}
    for i in range(n):
        for j in range(i+1,n):
            z=depths[:,i,j]
            if z.max()>1e-4:
                summary[NAMES[i]+'×'+NAMES[j]]=dict(peak_mm=z.max(),frame=z.argmax()/8,over_0p25_steps=int((z>.25).sum()),over_1_steps=int((z>1).sum()))
    dump(folder/'sat.json',summary)
    for k,d in sorted(summary.items(),key=lambda x:-x[1]['peak_mm'])[:18]:print(k,d)
if __name__=='__main__':audit(D/sys.argv[1],D/'d00_cooking/cooked.json')
