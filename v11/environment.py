"""Bounded, static reset calibration. All lengths in the manifest use millimetres."""
from pathlib import Path
import math
from experiments.io import load,sha,digest,plain,ROOT

# Search envelopes are engineering safeguards. Per-fit evidence defines narrower admissible ranges.
LIMITS={17:(20.,14.,0.),39:(55.,15.,90.),5:(55.,18.,90.)}
NAMES={17:"press",39:"watch",5:"hang"}


def baseline(task,ep):
    from .worker import adapter
    a=adapter(task)
    if task==17: return load(a.packet(ep)/"layout.json")
    if task==39: return a.layout(ep)
    if task==5: return load(a.CORE/"layout.json")
    raise ValueError("No registered reset")


def valid_scalar(x):
    return type(x) in (int,float) and math.isfinite(x)


def validate(task,ep,cand,original=None):
    ref=baseline(task,ep) if original is None else original
    if not isinstance(cand,dict) or set(cand)!={"layout","table_mm","model","evidence"}:
        raise ValueError("Expected only layout, table_mm, model and evidence")
    if type(cand["evidence"]) is not str or len(cand["evidence"].strip())<10:
        raise ValueError("Each reset needs a source-based explanation")
    xy,h,yaw=LIMITS[task]
    if not valid_scalar(cand["table_mm"]) or abs(cand["table_mm"])>h:
        raise ValueError("Table registration outside the allowed interval")
    if not isinstance(cand["layout"],list) or len(cand["layout"])!=len(ref):
        raise ValueError("One initial pose required per asset")
    for i,(p,r) in enumerate(zip(cand["layout"],ref,strict=True)):
        if type(p) is not list or len(p)!=4 or not all(map(valid_scalar,p)):
            raise ValueError("Invalid initial pose")
        if (math.dist(p[:2],r[:2])>xy+1e-7 or r[2]!=p[2] or abs((p[3]-r[3]+180)%360-180)>yaw+1e-7
            or (task==17 and i>=3 and p!=r) or not (0<=p[0]<=1200 and 0<=p[1]<=610)):
            raise ValueError("Pose outside registered envelope for object "+str(i))
    if not isinstance(cand["model"],dict) or not all(map(valid_scalar,cand["model"].values())):
        raise ValueError("Invalid physical parameters")
    return cand


def get(out):
    path=Path(out)/"environment.json"
    return load(path) if path.is_file() else None


def height(out):
    c=get(out)
    return c['table_mm'] if c else 0.


def layout(task,ep,out):
    c=get(out)
    if c is None:return baseline(task,ep)
    validate(task,ep,c)
    return [[x,y,z+c["table_mm"],angle] for x,y,z,angle in c["layout"]]


def apply_floor(stack,engine,out):
    """Shift the two worktop collision panels as one static support, never a robot body."""
    from unittest.mock import patch
    dh=height(out)/1000
    original=engine.Shape.body
    def body(self,name,m,*args,**kwargs):
        if name=="Floor":
            m=m.copy()
            m[2,3]+=dh
        return original(self,name,m,*args,**kwargs)
    stack.enter_context(patch.object(engine.Shape,"body",body))


def readback(task,ep,out,model):
    from pxr import Usd,UsdGeom
    c=get(out)
    if c is None:return None
    validate(task,ep,c)
    if model!=c['model']:raise ValueError("Model differs from reset manifest")
    st=Usd.Stage.Open(str(Path(out)/'construction.usdc'))
    def transform(name):
        p=st.GetPrimAtPath('/World/E000/'+name)
        return UsdGeom.Xformable(p).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    floor=1000*float(transform("Floor").ExtractTranslation()[2])+17.5
    if abs(floor-c["table_mm"])>1.e-6: raise ValueError("Table displacement mismatch")
    ids={17:[0,1,2,10,11],39:list(range(11)),5:[0,1,2]}[task]
    for j,entry in zip(ids,layout(task,ep,out),strict=True):
        a=transform(f"D{j:02d}")
        pos=[1000*x for x in a.ExtractTranslation()]
        yaw=math.degrees(math.atan2(a[0][1],a[0][0]))
        if math.dist(pos,entry[:3])>1e-4 or abs((yaw-entry[3]+180)%360-180)>1e-4:
            raise ValueError("Construction pose mismatch for body "+str(j))
    return dict(environment_sha256=digest(c),table_mm=c["table_mm"],layout=c['layout'],
                origin="Pre-settle stage readback. This is registration evidence only.")


def export_table(out,task):
    from pxr import Usd,Gf
    dh=height(out)/1000.
    st=Usd.Stage.Open(str(Path(out)/"replay.usdc"))
    for p in st.GetPrimAtPath('/World/Lab').GetChildren():
        if p.GetName().startswith(('Worktop','Bench','Edge','Post')):
            a=p.GetAttribute('xformOp:translate')
            x,y,z=a.Get()
            a.Set(Gf.Vec3d(x,y,z+dh))
    st.GetPrimAtPath('/World').SetCustomDataByKey("motion","Strict measured follower. Solved dynamics for playback.")
    st.GetRootLayer().Save()
