"""Shared inputs for Plug In Charger. All simulation transforms use metres and XYZW."""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'real2sim'))
from common import ROOT,J,load,dump,rotation,np,lru_cache,gzip,zipfile,json
D=ROOT/'outputs/wire20b_238'
W=D/'work'
LINKS=16
OBJECTS=['strip','adapter']+['cable%02d'%j for j in range(LINKS)]+['plug']
BODIES=OBJECTS+['L0','L1','R0','R1']
NAMES=BODIES+['table','YAM_shell']
PAD=len(OBJECTS)
PLUG=PAD-1
# Six blade pair centres in strip-local coordinates from the SDK mesh.
SLOTS=40.4-28.1*np.arange(6)
from scipy.spatial.transform import Rotation as Rot
from model16 import HZ,SUB
@lru_cache(None)
def catalog():
    with zipfile.ZipFile(ROOT/'assets/se3labs/0.0.4/se3labs-0.0.4-py3-none-any.whl') as z:
        return json.loads(gzip.decompress(z.read('se3labs/sdk/eval/tasks/rests.json.gz')))['ROBODOJO-REAL-20']
@lru_cache(None)
def raw(i):
    b=catalog()[['power_strip_six_outlets_unplugged','white_usb_adapter'][i]];s=b['solid'];r=b['rests'][0]
    # Re-express SDK rest poses in a right handed frame. The power lead runs toward the near edge.
    xyz=(np.array(s['vertices'])@np.array(r['rotation']).T+r['position'])*[1000,-1000,1000]
    return xyz,np.array(s['triangles'],dtype=int)[:,::-1],np.array(s['colors'])
@lru_cache(None)
def mesh(i):
    xyz,t,c=raw(0 if i!=1 else 1)
    if i==1:return xyz-[0,0,21],t,c
    # Connected components separate the fixed strain relief and the terminal plug from wire segments.
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    n,m=connected_components(coo_matrix((np.ones(t.size),(t.ravel(),np.roll(t,1,axis=1).ravel())),shape=(len(xyz),)*2),directed=False)
    keep=np.zeros(len(xyz),bool)
    for j in range(n):
        v=xyz[m==j]
        if (v[:,1].max()<-80 and len(v)!=26 if i==PLUG else v[:,1].min()>-23 and v[:,0].max()<134):keep[m==j]=True
    take,ids=np.unique(t[keep[t].all(1)],return_inverse=True)
    if i==PLUG:
        pts=xyz[take]+[53.,124.,-12.2];pts=pts[:,[1,0,2]];pts[:,1]*=-1
    else:pts=xyz[take]+[8.2,0.,-16.]
    return pts,ids.reshape(-1,3),c[take]
def camera():
    a=load(J/'station.json')
    return np.array(a['topdown_K']),np.array(a['topdown_distortion'])
def lens(p,dist):
    a,b,c,d,e=dist
    x,y=p.T;r=x*x+y*y
    return p*(1+r*(a+r*(b+r*e)))[:,None]+np.c_[2*c*x*y+d*(r+2*x*x),2*d*x*y+c*(r+2*y*y)]
def project(xyz,extrinsic,distorted=True):
    K,d=camera();M=np.array(extrinsic['R']);o=np.array(extrinsic['eye_mm'])
    xyz=(np.array(xyz).reshape(-1,3)-o)@M.T
    uv=xyz[:,:2]/xyz[:,2:]
    if distorted:uv=lens(uv,d)
    return uv@K[:2,:2].T+K[:2,2]
def world(uv,z,extrinsic):
    K,d=camera();xy=(np.asarray(uv).reshape(-1,2)-K[:2,2])/np.diag(K)[:2]
    p=xy.copy()
    for i in range(8):p+=xy-lens(p,d)
    rays=np.c_[p,np.ones(len(p))]@np.array(extrinsic['R']);o=np.array(extrinsic['eye_mm'])
    return o+rays*((np.asarray(z)-o[2])/rays[:,2])[:,None]
