"""Forward replay and contact logging. All object motion comes from the solver."""
from base39 import *
from adapt39 import targets
import env39 as E
import time,csv
def run(tag,cfg,stop=None,full=False,check=True,commands=None,extra=0):
    t=time.time()
    dst=D/tag;dst.mkdir(exist_ok=True,parents=True)
    if check and (dst/'states.npz').exists():raise FileExistsError(dst)
    par=cfg.get('params',load(J/'world39.json'));layout=cfg.get('initial',load(J/'layout39.json'))
    if commands is None:q0,a=targets(cfg)
    else:q0,a=commands
    if stop is not None:a=a[:stop]
    if extra:a=np.concatenate([a,np.tile(a[-1],(extra,1))])
    q,T,u=E.path(q0,a,par);n=len(q)
    b=E.Batch([layout],u[0,None],[par],dst/'construction.usdc' if full else None)
    B=E.BODY;hit=np.zeros((n,B+2,B+2),'f4')
    states=np.empty((n,B,7),'f4');states[0]=b.read()[0]
    if full:
        file=open(dst/'contacts.csv','w');writer=csv.writer(file)
        writer.writerow('frame step i j shape_a shape_b impulse_Ns min_sep_mm x_mm y_mm z_mm'.split())
        shape={E.PhysicsSchemaTools.sdfPathToInt(str(p.GetPath())):str(p.GetPath()).split('/E000/')[-1] for p in b.st.Traverse() if p.HasAPI(E.P.CollisionAPI)}
        dump(dst/'shapes.json',{name:b.lookup[code][1] for code,name in shape.items()})
        live=np.empty((len(u),B,7),'f4');live[0]=states[0]
        dump(dst/'inertia.json',dict(mass=b.body.get_masses()[b.order],com=b.body.get_coms()[b.order],inertia=b.body.get_inertias()[b.order]))
    try:
        for ii,driver in enumerate(u[1:]):
            b.step(driver[None]);idx=ii//E.SUB+1
            if full:live[ii+1]=b.read()[0]
            if ii%E.SUB==E.SUB-1:states[idx]=b.read()[0]
            if not full and not 884<=idx<=946:continue
            rows,pts=b.sim.get_contact_report()[:2]
            for h in rows:
                if not h.num_contact_data:continue
                i,j=b.lookup[h.collider0][1],b.lookup[h.collider1][1]
                imp=0.;sx=sy=sz=0.;sep=10.
                for m in range(h.contact_data_offset,h.contact_data_offset+h.num_contact_data):
                    pt=pts[m];x,y,z=pt.impulse
                    w=(x*x+y*y+z*z)**.5
                    if w<=0:continue
                    imp+=w
                    x,y,z=pt.position;sx+=w*x;sy+=w*y;sz+=w*z;sep=min(sep,pt.separation)
                if imp<=1e-7:continue
                hit[idx,i,j]+=imp;hit[idx,j,i]+=imp
                if not full:continue
                if i==B or j==B:
                    if not any(k in range(11,15) for k in (i,j)):continue
                writer.writerow((idx,ii%E.SUB,i,j,shape[h.collider0],shape[h.collider1],round(imp,9),round(sep*1000,4),round(sx*1e3/imp,3),round(sy*1e3/imp,3),round(sz*1e3/imp,3)))
    finally:
        if full:file.close()
        b.close()
    assert np.isfinite(states).all()
    dump(dst/'recipe.json',{**cfg,'params':par,'initial':layout})
    if full:
        np.savez_compressed(dst/'substeps.npz',pose=live,t=np.arange(len(live))/E.HZ)
    np.savez_compressed(dst/'hits.npz',imp=hit)
    np.savez_compressed(dst/'states.npz',q=q,tcp=T,pose=states,commands=a,t=np.arange(n)/30)
    print('SOLVED',tag,round(time.time()-t,1),n, 'peaks', ' '.join(str(round(x)) for x in np.max(states[:,:8,2],axis=0)*1e3),'end',np.rint(states[-1,:11,:2].T*1000).astype(int).tolist(),flush=True)

def main(mode,app):
    import os,code
    from adapt39 import back_home
    folder=Path(os.environ['RUN39'])
    cfg=load(J/'demo39.json')
    if mode=='direct':cfg={'mode':'action'}
    if mode=='stiff':
        par=load(J/'world39.json')
        par['strap_k_Nm_per_rad']=[8*x for x in par['strap_k_Nm_per_rad']]
        par['lug_spring']*=8
        par['black_lug']['lug_spring']*=8
        cfg.update(params=par,probe='eight times the band and lug bending stiffness')
    q0,a=targets(cfg);layout=load(J/'layout39.json')
    params=cfg.get('params',load(J/'world39.json'))
    actions=back_home(a,q0)
    if mode=='open':
        actions[832:1005,13]=1.
        cfg['probe']='keep right gripper open, command rows 832..1004'
    end=60
    if mode in ('direct','measured'):actions=a;end=0
    if mode=='measured':cfg={};q0,actions=targets(cfg)
    if mode=='custom':
        actions=np.load(os.environ['CUSTOM39'],allow_pickle=False)
        if actions.ndim!=2 or actions.shape[1]!=14 or len(actions)<1:raise ValueError('Expected N x 14')
        cfg={'mode':'custom'};end=0
    if mode in ('console','construct'):
        env=E.World(params)
        try:
            obs=env.reset(layout,q0,folder/'construction.usdc')
            print('Initial XYZ (m)',obs['pose'][:11,:3],flush=True)
            if mode=='console':
                code.interact('obs = env.step(actions[0])  |  Ctrl+D exits',local=locals())
                return
            dump(folder/'recipe.json',dict(initial=layout,params=params))
            np.savez_compressed(folder/'states.npz',pose=obs['pose'][None],q=obs['q'][None],tcp=obs['tcp'][None])
        finally:env.close()
    else:run(folder,cfg,full=True,commands=(q0,actions),extra=end)
    from export39 import export
    export(folder)
    if mode=='construct':
        (folder/'replay.usdc').rename(folder/'initial_visual.usdc')
    if mode=='test':
        ref=Path(os.environ.get("REF39",D/'final'))
        d=dict(np.load(folder/'states.npz'))
        baseline=np.load(ref/'states.npz')
        np.testing.assert_array_equal(d['commands'],baseline['commands'])
        np.testing.assert_array_equal(np.load(folder/'substeps.npz')['pose'],np.load(ref/'substeps.npz')['pose'])
        print('MATCH',len(d['pose']),'frames',flush=True)
        env=E.World(params)
        try:
            results=[env.reset(layout,q0)['pose']]
            for act in d['commands']:results.append(env.step(act,contacts=False)['pose'])
            np.testing.assert_array_equal(np.array(results),d['pose'])
            print('ONLINE MATCH',flush=True)
            obs=env.reset(layout,q0)
            v=env.step(d['commands'][0])
            np.testing.assert_allclose(v['contacts'],np.load(folder/'hits.npz')['imp'][1],atol=1e-6)
        finally:env.close()
    if mode in ('replay','custom'):
        from render39 import capture
        capture(app,folder,'wide')
        if mode=='replay':
            for v in ('top','profile','wrist'):capture(app,folder,v,0,len(a)+1)
