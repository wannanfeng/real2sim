"""A separate instrument on the same worktop. Only the probe target changes between branches."""
from base20 import *
from world20 import Shape,Batch,xf,material,G,PhysicsSchemaTools,forward,encode,BODY,uncode
class ProbeShape(Shape):
    def __init__(self,batch,index,x0,initial,par):
        super().__init__(batch,index,x0,initial,par)
        self.m=material(self.st,self.prefix+'rod_mu',.6)
        self.body('Rod',xf([.511,.304,.068]),.01,True)
        rod=G.Capsule.Define(self.st,self.path+'/shaft')
        rod.CreateAxisAttr('Z');rod.CreateRadiusAttr(.008);rod.CreateHeightAttr(.048)
        self.shape(rod.GetPrim())
        batch.lookup[PhysicsSchemaTools.sdfPathToInt(str(rod.GetPath()))]=(0,BODY+2,'probe')
class Instrumented(Batch):
    lane_type=ProbeShape

def test_probe(root,key,touch,near=False):
    out=root/key;out.mkdir(parents=True,exist_ok=True)
    par=load(HERE/'world.json');layout=load(HERE/'layout.json')
    q0=np.load(W/'obs.npz')['q'][:1];t,targets=forward(q0,par['offset']);frames=encode(targets)
    b=Instrumented([layout],frames,[par],out/'construction.usdc')
    try:
        rod=b.sv.create_rigid_body_view('/World/E000/Rod')
        assert rod.count==1
        p=[b.read()[0].copy()];imp=[np.zeros((BODY+3,BODY+3),dtype='f4')];u=[[.511,.304,.068]]
        def smooth(x):
            v=min(1,max(0,x));return v*v*(3-2*v)
        for i in range(1,150*8+1):
            n=i/8
            z=.068-(.035 if touch else 0.)*smooth((n-10)/15)*(1-smooth((n-110)/15))
            if near:
                x=.511-.045*smooth(n/10)
                y=.304+.090*smooth(n/10)+.134*smooth((n-25)/85)
            else:
                x=.511+.243*smooth((n-25)/85)
                y=.304
            u.append([x,y,z])
            rod.set_kinematic_targets(np.array([[x,y,z,0,0,0,1]],'f4'),np.array([0],'uint32'))
            b.step(frames);p.append(b.read()[0].copy())
            mat=np.zeros_like(imp[0])
            rows,pts=b.sim.get_contact_report()[:2]
            for h in rows:
                if not h.num_contact_data:continue
                a,c=b.lookup[h.collider0][1],b.lookup[h.collider1][1]
                for idx in range(h.contact_data_offset,h.contact_data_offset+h.num_contact_data):
                    j=np.linalg.norm(pts[idx].impulse)
                    if j>1e-7:mat[a,c]+=j;mat[c,a]+=j
            imp.append(mat)
    finally:rod=None;b.close()
    np.savez_compressed(out/'probe.npz',pose=p,imp=imp,rod=u,t=np.arange(len(p))/HZ)
    print('PROBE',key,probe_metrics(out),flush=True)
def probe_metrics(f):
    z=np.load(f/'probe.npz')
    p=z['pose'];imp=z['imp'];a=imp[:,BODY+2,:]
    ids=np.flatnonzero(a.max(0)>1.e-6)
    hit=np.flatnonzero(a.sum(1)>1e-6)
    move=np.linalg.norm(p[...,:3]-p[:1,:,:3],axis=2)*1000
    return dict(bodies_touched=ids.tolist(),first_hit_frame=float(hit[0]/8)if len(hit)else None,
        sum_point_impulses_Ns=float(a.sum()),strip_travel_mm=float(move[:,0].max()),
        adapter_travel_mm=float(move[:,1].max()),terminal_travel_mm=float(move[:,PLUG].max()),
        cable_peak_mm=float(move[:,2:PLUG].max()))
def bench(root):
    for key,touch in [('touch',True),('above',False),('near',True),('near_above',False)]:
        test_probe(root,key,touch,key.startswith('near'))

def render_probes(root,app):
    from scene20 import export
    from render20 import capture
    from base20 import dump
    for key in ['near','near_above','touch','above']:
        folder=root/key
        z=np.load(folder/'probe.npz');q0=np.load(W/'obs.npz')['q'][:1]
        pose=z['pose'][::8];q=np.repeat(q0,len(pose),axis=0)
        par=load(HERE/'world.json');tcp=forward(q,par['offset'])[0]
        np.savez_compressed(folder/'states.npz',pose=pose,q=q,tcp=tcp,t=z['t'][::8])
        dump(folder/'config.json',dict(params=par,layout=load(HERE/'layout.json'),mode='probe'))
        export(folder)
        capture(app,folder,views=['bench'])
