"""A physical three-button panel. No dependence on reference trajectories or episode phase."""
from physics17 import *
from arm21 import forward,DRIVERS,ORDER,fingers21,path
from solve21 import Arm21
from common import J,load,mesh,digits,NAMES,strokes
from physics17 import Lane as Core
class Shape(Arm21,Core):
    def __init__(self,batch,index,x0,initial,par):
        self.batch=batch;self.st=batch.st;self.offset=batch.offset[index];self.i=index
        self.prefix='/World/E%03d/'%index
        self.mats={};self.tf=[];self.cnt=0
        def mat(mu):
            if mu not in self.mats:self.mats[mu]=material(self.st,self.prefix+'M'+str(len(self.mats)),mu)
            self.m=self.mats[mu]
        mat(par['table_mu'])
        self.body('Floor',xf([.6,.305,-.0175]),None,False,False);self.box(None,None)
        m=[xf(np.asarray(a[:3])*.001,basis(np.deg2rad(a[3]))) for a in x0]
        for i in range(6):
            mat(par['base_mu' if i<3 else 'cap_mu'])
            self.add(i,m[i%3],par['base_mass' if i<3 else 'cap_mass'],2.0)
            # Convex shell for the cap and external footprint for the free base.
            pts=mesh(i)[0]*.001
            hull=ConvexHull(pts)
            idx,tri=np.unique(hull.simplices.ravel(),return_inverse=True)
            Core.hull(self,pts[idx].astype('f4'),tri.ravel().astype('i4'))
            X.PhysxConvexHullCollisionAPI.Apply(self.st.GetPrimAtPath(self.path+'/hull%d'%(self.cnt-1))).CreateHullVertexLimitAttr(255)
            if i>=3:
                j=P.PrismaticJoint.Define(self.st,self.prefix+'Slider%d'%(i-3))
                j.CreateBody0Rel().SetTargets([self.prefix+'D%02d'%(i-3)])
                j.CreateBody1Rel().SetTargets([self.path])
                j.CreateAxisAttr('Z')
                j.CreateLowerLimitAttr(-par['stroke_mm']*.001);j.CreateUpperLimitAttr(0.)
                j.CreateCollisionEnabledAttr(False)
                drive=P.DriveAPI.Apply(j.GetPrim(),'linear')
                drive.CreateTypeAttr('force');drive.CreateStiffnessAttr(par['stiffness'])
                drive.CreateDampingAttr(par['damping'])
                drive.CreateTargetPositionAttr(par['preload_mm']*.001)
        mat(par['grip_mu'])
        for k,z in enumerate(initial):self.body('K%02d'%k,uncode(z),.08,True)
        for k,z in enumerate(initial[:4]):
            self.add(6+k,uncode(z),.034)
            for v,t in fingers21()[k]:Core.hull(self,v,t)
            self.wrist(k,par)
            side='left' if k<2 else 'right'
            prim=self.st.GetPrimAtPath(self.prefix+'D%02d'%(6+k))
            P.FilteredPairsAPI.Apply(prim).CreateFilteredPairsRel().SetTargets(
                [self.prefix+'K%02d'%num for num,key in enumerate(ORDER,4) if key in (side+'_gripper',side+'_camera')]+[self.prefix+'D%02d'%(6+(k^1))])
        mat(.63)
        for i in (10,11):
            self.add(i,m[i-7],par['number_mass'],1.)
            for c,sz,angle in digits(i):
                self.box(c,sz)
                prim=G.Xformable(self.st.GetPrimAtPath(self.path+'/shape%d'%(self.cnt-1)))
                tr,sc=prim.GetOrderedXformOps()
                z=prim.AddRotateZOp();z.Set(float(angle));prim.SetXformOpOrder([tr,z,sc])
        assert len(self.tf)==BODY
        for i in range(BODY):
            api=X.PhysxRigidBodyAPI(self.st.GetPrimAtPath(self.prefix+'D%02d'%i))
            api.CreateSolverPositionIterationCountAttr(par['iterations'][0]);api.CreateSolverVelocityIterationCountAttr(par['iterations'][1])
    def shape(self,p):
        super().shape(p)
        name=self.name
        X.PhysxCollisionAPI(p).CreateContactOffsetAttr(.00045)
        cat=int(name[1:]) if name[0]=='D' else BODY if name=='Floor' else BODY+1
        self.batch.lookup[PhysicsSchemaTools.sdfPathToInt(str(p.GetPath()))]=(self.i,cat)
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
            drv.CreateDampingAttr(float(2*np.sqrt(stiffness*par['pad_mass'])))
            drv.CreateMaxForceAttr(float(par['pad_limit'] if along else par['trans_limit']))
            drv.CreateTargetPositionAttr(0.)
class Batch:
    lane_type=Shape
    def __init__(self,layouts,init,params,save=None):
        self.n=len(params)
        self.lookup={}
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
        for _ in range(HZ//4-1):self.advance()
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


class Switches:
    """Hysteresis at the spring, read at each physics substep."""
    def __init__(self,par):
        self.down=np.zeros(3,bool);self.events=[];self.releases=[];self.par=par
    def update(self,x,step):
        is_new=(~self.down)&(x>=self.par['threshold_mm'])
        released=self.down&(x<=self.par['release_mm'])
        for i in np.flatnonzero(is_new):self.events.append([int(step),int(i)])
        for i in np.flatnonzero(released):self.releases.append([int(step),int(i)])
        self.down=(self.down|is_new)&~released

class World:
    def __init__(self,params=None):
        self.params=copy.deepcopy(params or load(J/'world.json'))
        self.engine=None
    def close(self):
        if self.engine is not None:self.engine.close()
        self.engine=None
    def reset(self,layout,q0,save=None):
        self.close();x=np.asarray(layout,float);self.q=np.asarray(q0,float)
        if x.shape!=(5,4) or self.q.shape!=(14,) or not np.isfinite(np.r_[x.ravel(),self.q]).all():
            raise ValueError('Expected 5 initial poses and 14 robot targets')
        self.q=np.clip(self.q,*LIMITS.T)
        t,f=forward(self.q[None],self.params['offset'])
        self.engine=Batch([x],encode(f),[self.params],save)
        self.n=0;self.switch=Switches(self.params)
        self.state=self.engine.read()[0].copy()
        return self.observe(t[0],np.zeros((BODY+2,BODY+2)))
    def observe(self,t,contacts):
        return dict(pose=self.state.copy(),q=self.q.copy(),tcp=t.copy(),contacts=contacts,
            stroke=strokes(self.state),pressed=self.switch.down.copy(),events=list(self.switch.events),
            names=NAMES[:],time=self.n/HZ)
    def advance(self,u,contacts=True):
        self.n+=1;b=self.engine
        b.step(u[None]);self.state=b.read()[0].copy()
        self.switch.update(strokes(self.state),self.n)
        mat=np.zeros((BODY+2,BODY+2),dtype=np.float32)
        if contacts:
            rows,pts=b.sim.get_contact_report()[:2]
            for h in rows:
                if not h.num_contact_data:continue
                i,j=b.lookup[h.collider0][1],b.lookup[h.collider1][1]
                for k in range(h.contact_data_offset,h.contact_data_offset+h.num_contact_data):
                    x,y,z=pts[k].impulse;imp=(x*x+y*y+z*z)**.5
                    if imp>1e-7:mat[i,j]+=imp;mat[j,i]+=imp
        return mat
    def step(self,action):
        if self.engine is None:raise RuntimeError('reset first')
        a=np.asarray(action,float)
        if a.shape!=(14,) or not np.isfinite(a).all():raise ValueError('14 finite joint and grip targets required')
        q,t,u=path(self.q,a[None],self.params)
        m=sum(self.advance(k)for k in u[1:])
        self.q=q[-1];return self.observe(t[-1],m)
