"""Contact-driven PhysX world. reset(layout,q0,parameters), step(action); no object targets."""
from physics17 import *
from arm21 import forward,encode,DRIVERS,ORDER,shells21,fingers21
from geometry39 import *
from base39 import load,J,NAMES
from physics17 import Lane as Core
from solve21 import Arm21
from arm21 import path
from geometry39 import BODY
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
        for i,name in enumerate(NAMES):
            mat(par['mu'][i]);self.add(i,m[i],par['mass'][i],par['angular_damping'])
            if i<8:
                Core.hull(self,*convex(i))
                prim=self.st.GetPrimAtPath(self.path+"/hull%d"%(self.cnt-1))
                X.PhysxConvexHullCollisionAPI.Apply(prim).CreateHullVertexLimitAttr(255)
            else:
                self.box([0,0,1.7],[220,120,3.4])
                for v,t in walls():Core.hull(self,v,t)
                for s in (-1,1):
                    self.box([s*137.5,0,107],[10,170,6]);self.box([0,s*80,107],[266,10,6])
        mat(par['grip_mu'])
        for k,z in enumerate(initial):self.body('K%02d'%k,uncode(z),.08,True)
        for k,z in enumerate(initial[:4]):
            self.add(11+k,uncode(z),.034)
            for v,t in fingers21()[k]:Core.hull(self,v,t)
            self.wrist(k,par)
            side='left' if k<2 else 'right'
            p=self.st.GetPrimAtPath(self.prefix+'D%02d'%(11+k))
            fil=P.FilteredPairsAPI.Apply(p).CreateFilteredPairsRel()
            fil.SetTargets([self.prefix+'K%02d'%num for num,key in enumerate(ORDER,4) if key in (side+'_gripper',side+'_camera')]+[self.prefix+'D%02d'%(11+(k^1))])
        for j in (5,6,7):
            mat(par['mu'][j]);prev=0.
            for idx,(sign,h,a,b,mid) in zip(segment_ids(j),links(j)):
                if not h:prev=0.
                self.add(idx,m[j]@xf([mid*.001,0.,0.]),abs(a-b)*.001*par['strap_density_kg_m'][j-5],par['strap_drag'])
                width=21.8 if j==5 else 17.9
                self.box([0.,0.,0.],[abs(b-a)-.14,width,2.8 if j==5 else 2.65])
                if sign>0 and h==2:self.box([0,0,0],[6,width+3.5,5.7])
                joint=P.RevoluteJoint.Define(self.st,self.prefix+'Bend%d'%idx)
                joint.CreateBody0Rel().SetTargets([self.prefix+'D%02d'%(idx-1 if h else j)])
                joint.CreateBody1Rel().SetTargets([self.prefix+'D%02d'%idx])
                joint.CreateAxisAttr('Y')
                joint.CreateLocalPos0Attr(V([(a-prev)*.001,0,0]))
                joint.CreateLocalPos1Attr(V([(a-mid)*.001,0,0]))
                lug=h==0 and (('black_lug' in par) if j==5 else ('lug_spring' in par))
                elast=par.get('black_lug',{}) if j==5 else par
                lim=elast['lug_limit'] if lug else par['strap_limit_deg']
                joint.CreateLowerLimitAttr(-lim);joint.CreateUpperLimitAttr(lim)
                d=P.DriveAPI.Apply(joint.GetPrim(),'angular')
                d.CreateTypeAttr('force')
                d.CreateStiffnessAttr(float((elast['lug_spring'] if lug else par['strap_k_Nm_per_rad'][j-5])*np.pi/180))
                d.CreateDampingAttr(float((elast['lug_damp'] if lug else par['strap_d_Nms_per_rad'][j-5])*np.pi/180))
                d.CreateTargetPositionAttr(float(sign*elast.get('rest_deg' if h else 'lug_rest_deg',0)))
                prev=mid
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
        joint.CreateBody0Rel().SetTargets([root+'K%02d'%k]);joint.CreateBody1Rel().SetTargets([root+'D%02d'%(k+11)])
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


class World:
    """One step advances one 30 Hz action using eight PhysX substeps."""
    def __init__(self,params=None):
        self.params=copy.deepcopy(params or load(J/'world39.json'))
        self.engine=None
    def close(self):
        if self.engine is not None:self.engine.close()
        self.engine=None
    def reset(self,initial,q0,save=None):
        self.close()
        layout=np.array(initial,float);self.q=np.array(q0,float)
        if layout.shape!=(11,4) or self.q.shape!=(14,) or not np.isfinite(np.r_[layout.ravel(),self.q]).all():
            raise ValueError('Need 11 poses in mm, deg and 14 robot channels')
        self.q=np.clip(self.q,*LIMITS.T)
        tcp,drivers=forward(self.q[None],self.params['offset'])
        self.engine=Batch([layout],encode(drivers),[self.params],save)
        self.index=0
        return self._obs(tcp[0],np.zeros((BODY+2,BODY+2)))
    def _obs(self,tcp,c):
        p=self.engine.read()[0]
        gap=np.linalg.norm(p[[11,13],:3]-p[[12,14],:3],axis=1)-.0054
        return dict(q=self.q.copy(),tcp=tcp.copy(),pose=p.copy(),gap=gap,contacts=c,time=self.index/30,
                    names=NAMES+('L0','L1','R0','R1')+tuple(f'band{i}_{j}' for i in (5,6,7)for j in range(8)),
                    terminated=bool(p[:11,2].min()<-.1))
    def step(self,action,contacts=True):
        if self.engine is None:raise RuntimeError('reset first')
        a=np.asarray(action,float)
        if a.shape!=(14,) or not np.isfinite(a).all():raise ValueError('Expected 14 finite targets')
        q,tcp,u=path(self.q,a[None],self.params);b=self.engine
        c=np.zeros((BODY+2,BODY+2))
        for target in u[1:]:
            b.step(target[None])
            if not contacts:continue
            rows,pts=b.sim.get_contact_report()[:2]
            for h in rows:
                if not h.num_contact_data:continue
                i,j=b.lookup[h.collider0][1],b.lookup[h.collider1][1]
                total=0.
                for n in range(h.contact_data_offset,h.contact_data_offset+h.num_contact_data):
                    x,y,z=pts[n].impulse
                    total+=(x*x+y*y+z*z)**.5
                if total>1e-7:c[i,j]+=total;c[j,i]+=total
        self.index+=1;self.q=q[-1]
        return self._obs(tcp[-1],c if contacts else None)
