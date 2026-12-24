from pathlib import Path
import json, numpy as np,hashlib,gzip,zipfile
from functools import lru_cache
from scipy.spatial.transform import Rotation as Rot
from scipy.spatial import ConvexHull
J=Path(__file__).resolve().parent
ROOT=J.parents[1]
D=ROOT/'outputs/flex39c'
W=D/'work'
SRC=ROOT.parents[1]/'examples/experiment/39-487'
def load(p):return json.loads(Path(p).read_text())
def dump(p,u):
    p=Path(p);p.parent.mkdir(exist_ok=True,parents=True)
    p.write_text(json.dumps(u,indent=2,ensure_ascii=False,allow_nan=False,default=lambda x:x.tolist())+'\n')
@lru_cache(None)
def catalog():
    file=ROOT.parents[1]/"assets/se3labs/0.0.4/se3labs-0.0.4-py3-none-any.whl"
    if hashlib.sha256(file.read_bytes()).hexdigest()!="99c0a1e212579daa097697104904c58ad17cc158e5f1eb1dba379c6dd8e7387f":
        raise ValueError("SDK pin mismatch")
    with zipfile.ZipFile(file) as wheel:
        return json.loads(gzip.decompress(wheel.read("se3labs/sdk/eval/tasks/rests.json.gz")))["ROBODOJO-REAL-39"]
NAMES=('figurine_2','figurine_1','green_bell_pepper','yellow_bell_pepper','red_bell_pepper','black_smartwatch','red_band_watch','yellow_band_watch','blue_bin','orange_bin','yellow_bin')
@lru_cache(None)
def original(i):
    o=catalog()[NAMES[i]];s=o['solid'];r=o['rests'][0]
    v=(np.array(s['vertices'])@np.array(r['rotation']).T+r['position'])*[1000,-1000,1000]
    v[:,2]-=v[:,2].min()
    return v,np.asarray(s['triangles'])[:,::-1].copy(),np.array(s['colors'])
def camview(k):
    return np.load(SRC/(k+'.npy'),mmap_mode='r')
def obs():return dict(np.load(SRC/'obs.npz'))
def row(a):return ' '.join(str(int(x)) for x in np.rint(a))
