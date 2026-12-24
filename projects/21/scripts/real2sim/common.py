from pathlib import Path
import numpy as np,json,os,hashlib,gzip,zipfile
from functools import lru_cache
J=Path(__file__).resolve().parent
ROOT=J.parents[1]
D=Path(os.environ.get('PRESS_DIR',ROOT/'outputs/press17_170'))
W=D/'work'
def load(f):return json.loads(Path(f).read_text(encoding='utf8'))
def dump(f,obj):
    f=Path(f);f.parent.mkdir(exist_ok=True,parents=True)
    f.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,default=lambda a:a.tolist(),indent=2)+'\n')
BUTTONS=['left_button','middle_button','confirm_button']
NAMES=[n+'_base' for n in BUTTONS]+[n+'_cap' for n in BUTTONS]+['L0','L1','R0','R1','one','two']
@lru_cache(None)
def catalog():
    with zipfile.ZipFile(ROOT/'assets/se3labs/0.0.4/se3labs-0.0.4-py3-none-any.whl') as z:
        blob=z.read('se3labs/sdk/eval/tasks/rests.json.gz')
        return json.loads(gzip.decompress(blob))['ROBODOJO-REAL-17']
@lru_cache(None)
def mesh(i):
    a=catalog()[BUTTONS[i%3]];r=a['rests'][0];s=a['solid']
    xyz=(np.array(s['vertices'])@np.array(r['rotation']).T+r['position'])*[1000.,-1000.,1000.]
    xyz[:,2]-=xyz[:,2].min()
    colors=np.array(s['colors'])
    isbase=(colors==[6,8,9]).all(1)
    faces=np.asarray(s['triangles'])[:,::-1]
    assert (isbase[faces]==isbase[faces[:,0:1]]).all()
    sel=isbase if i<3 else ~isbase
    idx,t=np.unique(faces[sel[faces[:,0]]],return_inverse=True)
    assert len(idx)==sel.sum() and len(set(map(tuple,colors[idx])))==1
    return xyz[idx],t.reshape(-1,3),colors[idx[0]]
def digits(i):
    # Numeral pieces observed in episode 170, not present as meshes in the wheel.
    strokes=[(-16,20),(4,36),(4,-36)] if i==10 else [(-24,21),(-17,34),(10,36),(22,25),(19,9),(-22,-35),(24,-35)]
    for a,b in zip(strokes,strokes[1:]):
        delta=np.subtract(b,a);theta=np.degrees(np.arctan2(delta[1],delta[0]))
        yield np.r_[np.add(a,b)/2.,2.5],np.r_[np.linalg.norm(delta)+4,11.5,5],theta
def rotation(p):
    from scipy.spatial.transform import Rotation as Rot
    return Rot.from_quat(p[...,3:].reshape(-1,4)).as_matrix().reshape((*p.shape[:-1],3,3))
def strokes(p):
    base=rotation(p[...,:3,:])
    return -np.sum((p[...,3:6,:3]-p[...,:3,:3])*base[...,2],axis=-1)*1000.
