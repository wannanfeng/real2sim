"""Episode-independent SDK geometry and coordinate transforms."""
from pathlib import Path
import os,sys
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(HERE/'real2sim'))
from common import load,dump,np,lru_cache,gzip,zipfile,json,rotation
from model16 import HZ,SUB
from scipy.spatial.transform import Rotation as Rot
W=ROOT/'input'
D=ROOT/'outputs'
J=HERE/'real2sim'
OBJECTS=['rack','A','B'] # A = capped_tube_2 in the middle, B = capped_tube_1 on the left
BODIES=OBJECTS+['L0','L1','R0','R1']
NAMES=BODIES+['table','shell']
SDK=ROOT/'assets/se3labs/0.0.4/se3labs-0.0.4-py3-none-any.whl'
@lru_cache(None)
def catalog():
    with zipfile.ZipFile(SDK) as z:
        return json.loads(gzip.decompress(z.read('se3labs/sdk/eval/tasks/rests.json.gz')))['ROBODOJO-REAL-21']
KEYS=['orange_tube_rack_eight_tube_wells','capped_tube_2','capped_tube_1']
@lru_cache(None)
def mesh(i):
    s=catalog()[KEYS[i]]['solid']
    # SDK metric vertices preserved in a right-handed local frame, origin at rounded tip for tubes.
    return np.array(s['vertices'])*1000.,np.array(s['triangles'],int),np.array(s['colors'])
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
def rotation0(i,heading):
    if i==0:return Rot.from_euler('z',heading,degrees=True).as_matrix()
    ref=Rot.from_matrix(catalog()[KEYS[i]]['rests'][0]['rotation']).as_matrix()
    yaw=np.rad2deg(np.arctan2(ref[1,2],ref[0,2]))
    return Rot.from_euler('z',heading-yaw,degrees=True).as_matrix()@ref
def poses(layout):
    out=[]
    for i,(x,y,yaw) in enumerate(layout):
        R=rotation0(i,yaw); v=mesh(i)[0]@R.T
        p=np.r_[x,y,0]-([0.,0.,0.] if not i else R[:,2]*98.5)
        p[2]=.25-v[:,2].min()
        m=np.eye(4);m[:3,:3]=R;m[:3,3]=p*.001
        out.append(m)
    return out
WELLS=np.array([[x,y] for y in [18.5,-18.5]for x in [-73.,-36.5,0.,36.5,73.]])
