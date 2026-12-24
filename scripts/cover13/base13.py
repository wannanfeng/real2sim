"""Shared inputs for Cover Blocks. All simulation transforms use metres and XYZW."""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'real2sim'))
from common import ROOT,J,load,dump,rotation,np,lru_cache,gzip,zipfile,json
D=ROOT/'outputs/cover13_130'
W=D/'work'
BLOCKS=['dark_blue_block','light_blue_block','green_block']
CUPS=['yellow_cup_1','yellow_cup_3','yellow_cup_2']
OBJECTS=CUPS+BLOCKS
BODIES=OBJECTS+['L0','L1','R0','R1']
NAMES=BODIES+['table','YAM_shell']
from scipy.spatial.transform import Rotation as Rot
from model16 import HZ,SUB
@lru_cache(None)
def catalog():
    with zipfile.ZipFile(ROOT/'assets/se3labs/0.0.4/se3labs-0.0.4-py3-none-any.whl') as z:
        return json.loads(gzip.decompress(z.read('se3labs/sdk/eval/tasks/rests.json.gz')))['ROBODOJO-REAL-13']
@lru_cache(None)
def mesh(i):
    b=catalog()[OBJECTS[i]];s=b['solid'];r=b['rests'][0]
    xyz=(np.array(s['vertices'])@np.array(r['rotation']).T+r['position'])*[1000,-1000,1000]
    xyz[:,2]-=xyz[:,2].min()
    if i>=3:xyz[:,2]-=10
    return xyz,np.array(s['triangles'],dtype=int)[:,::-1],np.array(s['colors'])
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
