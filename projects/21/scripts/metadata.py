"""Record immutable input/asset references, dimensions and initial reprojection without touching the underlying assets."""
from tubes import *
import hashlib
from scipy.spatial import ConvexHull
from PIL import Image,ImageDraw
from geometry import radii
from arm21 import YAW21,forward,TRAVEL
def make():
    YAW21[:]=np.deg2rad([.21711709,-.95792040]);S=ROOT/'research'
    ep=load(W/'episode.json')
    with zipfile.ZipFile(SDK)as ar:
        task=next(k for k in ar.namelist()if k.endswith('/robodojo_real_21.py'))
        src={k:hashlib.sha256(ar.read(k)).hexdigest()for k in (task,'se3labs/sdk/eval/tasks/rests.json.gz')}
        assets=[k for k in ar.namelist()if k.lower().endswith(('.usd','.usda','.usdc','.urdf','.obj','.stl','.xml','.glb'))]
    def sha(p):
        with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
    a={str(f.relative_to(ROOT)):sha(f) for f in sorted((ROOT/'assets').rglob('*'))if f.is_file()}
    a.update({str(f.relative_to(ROOT)):sha(f)for f in [W/'obs.npz',W/'raw.npz',W/'episode.json',W/'inputs.json',J/'cameras.json']})
    dump(S/'sources.json',dict(dataset=load(W/'inputs.json'),files=a,wheel_members=src,all_standard_3d_files_in_sdk=assets,
       i2rt_revision=load(ROOT/'assets/i2rt/sources.json')['revision'],task=ep['tasks'][0],source=ep['source_episode']))
    Q=np.load(W/'obs.npz');q=Q['q'];raw=np.load(W/'raw.npz')
    nominal=poses(load(HERE/'layout.json'));rgb=np.load(W/'topdown_left.npy',mmap_mode='r')[0]
    im=Image.fromarray(rgb).resize((1920,1080));g=ImageDraw.Draw(im)
    et=load(HERE/'camera.json')
    dims=[]
    for i,m in enumerate(nominal):
        v,t,c=mesh(i);p=v@m[:3,:3].T+m[:3,3]*1000.;uv=project(p,et)
        ids=list(ConvexHull(uv).vertices)
        g.line([tuple(uv[j]*3+1)for j in ids+[ids[0]]],fill='#00d8f0',width=2)
        dims.append(dict(id=OBJECTS[i],sdk_key=KEYS[i],n_vertices=len(v),n_triangles=len(t),raw_aabb_mm=np.vstack([v.min(0),v.max(0)]),world_aabb_mm=np.vstack([p.min(0),p.max(0)]),nominal=m))
    im.crop((288,430,1540,820)).save(S/'initial.png')
    dump(S/'registration.json',dict(episode=277,length=len(q),timestamp_range_s=[Q['t'][0],Q['t'][-1]],delta_s=[np.diff(Q['t']).min(),np.diff(Q['t']).max()],
         measured_min=q.min(0),measured_max=q.max(0),max_velocity=np.abs(np.diff(q,axis=0)).max(0)*30,travel_per_side_mm=TRAVEL*1000,
         full_rate_s={s:[len(raw[s+'_timestamp']),np.median(np.diff(raw[s+'_timestamp']))]for s in ('left','right')},camera=et,
         manual_pixels_top_f0=dict(rack=[[414,184],[484,195],[481,224],[410,213]],A=[[298,186],[266,187]],B=[[139,222],[141,245]]),
         dims=dims,yaws_deg=np.degrees(YAW21)))
if __name__=='__main__':make()
