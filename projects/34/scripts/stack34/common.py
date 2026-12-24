from pathlib import Path
import numpy as np,json,sys,gzip,zipfile,hashlib
from scipy.spatial.transform import Rotation as Rot
from functools import lru_cache
J=Path(__file__).resolve().parent
ROOT=J.parents[1]
W=ROOT/'source'; META=ROOT/'meta';D=ROOT/'results'
SDK=ROOT/'assets/se3labs/0.0.4/se3labs-0.0.4-py3-none-any.whl'
COLORS=['red','orange','green','blue','purple']
NAMES=['board']+['starter_'+c for c in COLORS]+COLORS[:4]+['L0','L1','R0','R1']
SPOTS=np.array([-81.4,-38.9,-.1,39.3,81.7])
TOP=np.array([66.,56.,46.,36.,26.])
BODY=len(NAMES)
def load(f):return json.loads(Path(f).read_text())
def dump(f,data):
    f=Path(f);f.parent.mkdir(exist_ok=True,parents=True)
    f.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False,default=lambda x:x.tolist() if hasattr(x,'tolist') else str(x))+'\n')
def sha(f):
    h=hashlib.sha256()
    with Path(f).open('rb') as stream:
        for b in iter(lambda:stream.read(2**20),b''):h.update(b)
    return h.hexdigest()
def rotation(p):
    return Rot.from_quat(p[...,3:7].reshape(-1,4)).as_matrix().reshape(p.shape[:-1]+(3,3))
def yaw(p):
    return np.degrees(np.arctan2(p[...,1,0],p[...,0,0]))
