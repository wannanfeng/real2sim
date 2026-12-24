"""Independent dynamic props and compliant pads. No video, goal poses or clock events."""
from common import J,NAMES,load,dump,collision_data
from physics17 import *
from arm21 import forward,DRIVERS,ORDER,fingers21,path
from solve21 import Arm21
from physics17 import Lane as Core

class Shape(Arm21,Core):
    def __init__(self,batch,index,x0,initial,par):
        self.batch=batch;self.st=batch.st;self.offset=batch.offset[index];self.i=index
        self.prefix='/World/E%03d/'%index
        self.mats={};self.tf=[];self.cnt=0;self.par=par
        def mat(mu):
            if mu not in self.mats:self.mats[mu]=material(self.st,self.prefix+'M'+str(len(self.mats)),mu)
            self.m=self.mats[mu]
        mat(par['table_mu'])
        self.body('Floor',xf([.6,.305,-.0175]),None,False,False);self.box(None,None)
        m=[xf(np.asarray(a[:3])*.001,basis(np.deg2rad(a[3]))) for a in x0]
        for i in range(3):
            key='rack' if i==0 else 'mug'
            mat(par[key+'_mu']);self.add(i,m[i],par[key+'_mass'])
            if i in (1,2):
                body=X.PhysxRigidBodyAPI(self.st.GetPrimAtPath(self.path))
                if par.get('sleep_kg_m2_s2_per_kg') is not None:
                    body.CreateSleepThresholdAttr(float(par['sleep_kg_m2_s2_per_kg']))
                if 'free_angular_damping' in par:
                    body.CreateAngularDampingAttr(float(par['free_angular_damping']))
            for part,v,t in collision_data(i):self.make_hull(v,t,part)
        mat(par['grip_mu'])
        for k,z in enumerate(initial):self.body('K%02d'%k,uncode(z),.08,True)
        for k,z in enumerate(initial[:4]):
            self.add(3+k,uncode(z),.034)
            for j,(v,t) in enumerate(fingers21()[k]):self.make_hull(v,t,'finger_%d'%j)
            self.wrist(k,par)
            side='left' if k<2 else 'right'
            prim=self.st.GetPrimAtPath(self.prefix+'D%02d'%(3+k))
            P.FilteredPairsAPI.Apply(prim).CreateFilteredPairsRel().SetTargets(
                [self.prefix+'K%02d'%num for num,key in enumerate(ORDER,4) if key in (side+'_gripper',side+'_camera')]+[self.prefix+'D%02d'%(3+(k^1))])
        assert len(self.tf)==BODY
        for i in range(BODY):
            api=X.PhysxRigidBodyAPI(self.st.GetPrimAtPath(self.prefix+'D%02d'%i))
            api.CreateSolverPositionIterationCountAttr(par['iterations'][0]);api.CreateSolverVelocityIterationCountAttr(par['iterations'][1])
    def make_hull(self,v,t,part):
        Core.hull(self,v,t)
        p=self.st.GetPrimAtPath(self.path+'/hull%d'%(self.cnt-1))
        p.SetCustomDataByKey('section',part)
        X.PhysxConvexHullCollisionAPI.Apply(p).CreateHullVertexLimitAttr(255)
        self.batch.parts[PhysicsSchemaTools.sdfPathToInt(str(p.GetPath()))]=part
    def shape(self,p):
        super().shape(p)
        name=self.name
        a=X.PhysxCollisionAPI(p);a.CreateContactOffsetAttr(self.par['contact_mm']*.001)
        cat=int(name[1:]) if name[0]=='D' else BODY if name=='Floor' else BODY+1
        if 3<=cat<BODY:
            a.CreateTorsionalPatchRadiusAttr(self.par['torsion_mm']*.001)
            a.CreateMinTorsionalPatchRadiusAttr(self.par['torsion_mm']*.001)
        key=PhysicsSchemaTools.sdfPathToInt(str(p.GetPath()))
        self.batch.parts[key]=name if name[0]!='K' else ORDER[int(name[1:])-4]
        self.batch.lookup[key]=(self.i,cat)
    def wrist(self,k,par):
        # Translation servo with finite force and compliance off the closing axis as well.
        root=self.prefix
        joint=P.Joint.Define(self.st,root+'Wrist%d'%k)
        joint.CreateBody0Rel().SetTargets([root+'K%02d'%k]);joint.CreateBody1Rel().SetTargets([root+'D%02d'%(k+3)])
        for axis in ['rotX','rotY','rotZ']:
            lim=P.LimitAPI.Apply(joint.GetPrim(),axis)
            lim.CreateLowAttr(1.);lim.CreateHighAttr(-1.)
        for axis in ['transX','transY','transZ']:
            drv=P.DriveAPI.Apply(joint.GetPrim(),axis)
            along=axis=='transX'
            stiffness=par['pad_spring'] if along else par['transverse']
            drv.CreateTypeAttr('force')
            drv.CreateStiffnessAttr(float(stiffness))
            drv.CreateDampingAttr(float(2*np.sqrt(stiffness*.034)))
            drv.CreateMaxForceAttr(float(par['pad_limit'] if along else par['trans_limit']))
            drv.CreateTargetPositionAttr(0.)
class Batch:
    lane_type=Shape
    def __init__(self,layouts,init,params,save=None):
        self.n=len(params)
        self.lookup={};self.parts={}
        self.offset=np.array([[3*(i%6),3*(i//6),0.] for i in range(self.n)],np.float32)
        self.st=st=Usd.Stage.CreateInMemory()
        G.SetStageUpAxis(st,G.Tokens.z);G.SetStageMetersPerUnit(st,1.);P.SetStageKilogramsPerUnit(st,1.)
        st.SetDefaultPrim(G.Xform.Define(st,'/World').GetPrim())
        s=P.Scene.Define(st,'/World/Physics')
        s.CreateGravityDirectionAttr(Gf.Vec3f(0,0,-1));s.CreateGravityMagnitudeAttr(9.81)
        props=X.PhysxSceneAPI.Apply(s.GetPrim());props.CreateEnableGPUDynamicsAttr(False)
        props.CreateBroadphaseTypeAttr('MBP');props.CreateSolverTypeAttr('TGS')
        props.CreateTimeStepsPerSecondAttr(HZ)
        for i,x in enumerate(layouts):self.lane_type(self,i,x,init[i],params[i])
        if save:st.GetRootLayer().Export(str(save))
        self.cache=UsdUtils.StageCache.Get();self.sid=self.cache.Insert(st)
        self.sim=omni.physx.get_physx_simulation_interface()
        self.sim.attach_stage(self.sid.ToLongInt())
        self.tick=0
        self.advance()
        self.sv=tensors.create_simulation_view('numpy',self.sid.ToLongInt())
        self.driver=self.sv.create_rigid_body_view('/World/E*/K*')
        self.body=self.sv.create_rigid_body_view('/World/E*/D*')
        def key(p):
            _,_,a,b=p.split('/');return (int(a[1:]),int(b[1:]))
        self.slot=np.array([key(s) for s in self.driver.prim_paths])
        self.order=np.array([i*BODY+j for i,j in map(key,self.body.prim_paths)]).argsort()
        self.indices=np.arange(len(self.slot),dtype='uint32')
        assert len(self.slot)==DRIVERS*self.n and len(self.order)==BODY*self.n
        self.settle=[self.read()[0].copy()]
        for _ in range(HZ//4-1):
            self.advance();self.settle.append(self.read()[0].copy())
    def advance(self):
        self.tick+=1
        self.sim.simulate(1/HZ,self.tick/HZ);self.sim.fetch_results()
    def step(self,targets):
        batch=self.slot[:,0]
        x=targets[batch,self.slot[:,1]]
        x[:,:3]+=self.offset[batch]
        self.driver.set_kinematic_targets(x,self.indices)
        self.advance()
    def read(self):
        t=self.body.get_transforms()[self.order].reshape(self.n,BODY,7)
        t[:,:,:3]-=self.offset[:,None]
        return t
    def close(self):
        self.body=self.driver=self.sv=None
        self.sim.detach_stage();self.cache.Erase(self.sid)


class World:
    def __init__(self,params=None):
        self.params=copy.deepcopy(params or load(J/'world.json'));self.engine=None
    def close(self):
        if self.engine is not None:self.engine.close()
        self.engine=None
    def reset(self,layout,q0,save=None):
        self.close();x=np.asarray(layout,float);self.q=np.asarray(q0,float)
        if x.shape!=(3,4) or self.q.shape!=(14,) or not np.isfinite(np.r_[x.ravel(),self.q]).all():
            raise ValueError('Expected three initial XYZ/mm yaw/deg and 14 robot targets')
        self.q=np.clip(self.q,*LIMITS.T)
        t,f=forward(self.q[None],self.params['offset'])
        self.engine=b=Batch([x],encode(f),[self.params],save)
        self.n=0;self.state=b.read()[0].copy()
        self.parts=[(cat,b.parts[key])for key,(row,cat) in b.lookup.items()]
        self.ix={x:k for k,x in enumerate(b.lookup)}
        self.detail=[]
        return self.observe(t[0],np.zeros((BODY+2,BODY+2)))
    def observe(self,t,contacts):
        return dict(pose=self.state.copy(),q=self.q.copy(),tcp=t.copy(),contacts=contacts,
            names=NAMES[:],time=self.n/HZ)
    def advance(self,u,detail=False):
        self.n+=1;b=self.engine
        b.step(u[None]);self.state=b.read()[0].copy()
        mat=np.zeros((BODY+2,BODY+2),dtype=np.float32)
        rows,pts=b.sim.get_contact_report()[:2]
        for h in rows:
            if not h.num_contact_data:continue
            i,j=b.lookup[h.collider0][1],b.lookup[h.collider1][1]
            for k in range(h.contact_data_offset,h.contact_data_offset+h.num_contact_data):
                x,y,z=pts[k].impulse;imp=(x*x+y*y+z*z)**.5
                if imp>1e-8:
                    mat[i,j]+=imp;mat[j,i]+=imp
                    if detail and max(i,j)!=BODY:
                        pt=pts[k]
                        self.detail.append((self.n,self.ix[h.collider0],self.ix[h.collider1],imp,pt.separation,*pt.position))
        return mat
    def step(self,action):
        if self.engine is None:raise RuntimeError('reset first')
        a=np.asarray(action,float)
        if a.shape!=(14,) or not np.isfinite(a).all():raise ValueError('14 finite joint and grip targets required')
        q,t,u=path(self.q,a[None],self.params)
        m=sum(self.advance(k)for k in u[1:])
        self.q=q[-1];return self.observe(t[-1],m)

def cooked(b,folder):
    cook=omni.physx.get_physx_cooking_interface();out={};support={}
    axis=np.vstack([np.eye(3),-np.eye(3),np.random.default_rng(5).normal(size=(100,3))])
    axis/=np.linalg.norm(axis,axis=1)[:,None]
    for prim in b.st.Traverse():
        if not (prim.IsA(G.Mesh) and prim.HasAPI(P.CollisionAPI) and '/D0' in str(prim.GetPath())):continue
        key=str(prim.GetPath())
        name=key.split('/')[-2]+'_'+prim.GetCustomDataByKey('section')
        before=np.asarray(G.Mesh(prim).GetPointsAttr().Get())
        def cb(result,meshes):
            if len(meshes)!=1:raise RuntimeError('Convex cooking failed '+name)
            verts=np.array([list(v) for v in meshes[0].vertices]);out[name]=verts
            e=1000*((verts@axis.T).max(0)-(before@axis.T).max(0))
            support[name]=[len(before),len(verts),e.min(),e.max()]
        cook.request_convex_collision_representation(b.sid.ToLongInt(),PhysicsSchemaTools.sdfPathToInt(key),False,cb)
    dump(folder/'cooked.json',out)
    dump(folder/'geometry.json',dict(parts=len(out),support_nInput_nCooked_min_max_mm=support,mass=b.body.get_masses()[b.order],inertia=b.body.get_inertias()[b.order],com=b.body.get_coms()[b.order]))
    print('AUDIT convex parts',len(out),'max support error',np.abs(np.array(list(support.values()))[:,2:]).max(),flush=True)
