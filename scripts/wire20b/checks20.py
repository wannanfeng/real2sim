"""Regressions which would have caught a visually seated but rotating adapter."""
from base20 import *
from metrics20 import evaluate,write_csv,socket_metrics
from inspect20 import angles
from experiments20 import inserts
from arm21 import forward
from motion20 import commands
from liner20 import geometry
from verify20 import same
def measure(folder):
    z=np.load(folder/'substeps.npz');p=z['pose'];r=rotation(p)
    sm=socket_metrics(p,r)
    pre,end=603*8,618*8
    idx=slice(pre,end+1)
    rel=(p[:,PAD:PAD+2,:3]-p[:,1:2,:3])@r[:,1]*1000
    grip=z['imp'][idx,1,PAD:PAD+2]>1.e-6
    def change(m):return angles(m[end])-angles(m[pre])
    yaw=angles(sm['relative'])-90
    return dict(grip_full=bool(grip.all()),min_depth_mm=sm['depth'][idx].min(),
        strip_deg=change(r[:,0]),adapter_deg=change(r[:,1]),relative_deg=change(sm['relative']),
        relative_at_618_deg=yaw[end],fingers_deg=change(r[:,PAD:PAD+2]),
        fingers_in_adapter_frame_mm=np.linalg.norm(rel[idx]-rel[pre],axis=2).max(0),
        sum_contact_impulse_norms_Ns=z['imp'][idx,0,1].sum(),relative_end_deg=yaw[-1])
def revision(root=D,save=False):
    ref=root/'final';past=D/'old'
    old=np.load(past/'states.npz');new=np.load(ref/'states.npz')
    np.testing.assert_array_equal(load(past/'recipe.json')['ik']['0'][2],load(HERE/'previous.json')['ik']['0'][2])
    cmd=new['commands']
    rows,cols=np.where(old['commands']!=cmd)
    assert (min(rows),max(rows))==(570,678) and set(cols)==set(range(6))
    a=np.load(past/'substeps.npz');b=np.load(ref/'substeps.npz')
    np.testing.assert_array_equal(a['settle'],b['settle'])
    for key in ['pose','velocity','imp']:np.testing.assert_array_equal(a[key][:4514],b[key][:4514])
    np.testing.assert_array_equal(old['q'][:571],new['q'][:571])
    assert load(ref/'config.json')['layout']==load(past/'config.json')['layout']
    assert {k:v for k,v in load(ref/'config.json')['params'].items() if k!='liner'}==load(past/'world.json')
    measured=forward(np.load(W/'obs.npz')['q'],load(HERE/'world.json')['offset'])[0]
    def obs(t,n):return [*t[n,0,:3,3]*1000,angles(t[n,0,:3,:3])]
    wrist=[]
    for n in range(530,694):
        row=dict(frame=n)
        for label,t in [('real',measured),('old',old['tcp']),('new',new['tcp'])]:
            for key,value in zip(('x_mm','y_mm','z_mm','yaw_deg'),obs(t,n)):row[label+'_'+key]=value
        wrist.append(row)
    x=measure(ref);y=measure(root/'turn_test')
    assert y['grip_full'] and y['min_depth_mm']>=14 and y['relative_deg']>2. and x['relative_deg']<.2
    wd=root/'withdraw';p=np.load(wd/'substeps.npz')['pose']
    depth=socket_metrics(p,rotation(p))['depth']
    exit_frame=(np.flatnonzero((np.arange(len(p))>609*8)&(depth.max(1)<=0))[0]/8)
    assert exit_frame<635 and depth[635*8].max()<-10
    same(ref,root/'turn_test',603);same(ref,wd,609)
    base=evaluate(past,False);final=evaluate(ref,False)
    assert base['ledger']['checked']==52 and not base['accepted'] and final['accepted']
    sim={'old':base,'final':final}
    results=[]
    for tag,(mode,rec,params) in inserts().items():
        f=root/tag
        assert load(f/'config.json')['params']==params
        np.testing.assert_allclose(np.load(f/'states.npz')['commands'],commands(mode,rec)[1],rtol=1.e-8,atol=1.e-9)
        m=evaluate(f,False)
        sim[tag]=m
        assert not m['accepted'],tag
    for tag,key in [('old','yaw_abs'),('flat','yaw_abs'),('bad_command','yaw_abs'),('move_only','seat_overlap'),
                     ('turn_test','yaw_abs'),('withdraw','retained'),('no_leaf','yaw_per_frame'),('seal0','slide')]:
        assert key in sim[tag]['insertion']['failures'],tag
    def at(m,n):return next(v for v in m['anchors']if v['frame']==n)
    for key in ['strip_xy_mm','wire_mean_mm','plug_xy_mm']:
        assert at(final,595)[key]<=at(base,595)[key]
    for tag in ['old','flat','bad_command','move_only','no_leaf','seal0','final','turn_test','withdraw']:
        m=sim[tag];r=m['insertion'];u=at(m,595);v=at(m,693)
        results.append(dict(name=tag,accepted=m['accepted'],gates_52=m['ledger']['checked'],failed=' '.join(r['failures']),
            yaw_min_deg=r['yaw_min_deg'],yaw_max_deg=r['yaw_max_deg'],yaw_end_deg=r['yaw_end_deg'],
            yaw_max_frame_deg=r['yaw_max_frame_deg'],max_tip_mm=max(r['tip_max_radial_mm']),min_sdk_face_mm=r['min_sdk_face_mm'],
            wall_box_excess_mm=r['wall_box_excess_mm'],physx_rigid_mm=r['physx_rigid_mm'],physx_leaf_mm=r['physx_leaf_mm'],
            strip595_mm=u['strip_xy_mm'],angle595_deg=u['strip_angle_deg'],wire595_mm=u['wire_mean_mm'],plug595_mm=u['plug_xy_mm'],
            strip693_mm=v['strip_xy_mm'],angle693_deg=v['strip_angle_deg'],wire693_mm=v['wire_mean_mm'],plug693_mm=v['plug_xy_mm']))
    v=mesh(1)[0];blade=v[v[:,2]>20.01]
    info=dict(checked_prefix_through=564.125,changed_rows=[min(rows),max(rows)],changed_columns=sorted(set(cols)),
        slots_xyz_mm=geometry(),blade_extents_mm=[dict(lo=a.min(0),hi=a.max(0))for a in [blade[blade[:,0]<0],blade[blade[:,0]>0]]],
        turn_603_to_618=dict(reference=x,disturbed=y),withdraw_both_out_frame=exit_frame,withdraw_depth_635_mm=depth[635*8],results=results)
    if save:
        for key in ['turn_test','withdraw']:np.save(root/(key+'_actions.npy'),np.load(root/key/'states.npz')['commands'])
        write_csv(root/'wrist.csv',wrist);write_csv(root/'revision.csv',results);dump(root/'revision.json',info)
    else:
        # Re-evaluate both passing and deliberately failed runs from their physical samples.
        saved=load(root/'revision.json')
        for i,rec in enumerate(results):
            for k,v in rec.items():
                if isinstance(v,str):assert v==saved['results'][i][k]
                else:np.testing.assert_allclose(v,saved['results'][i][k],rtol=1.e-6,atol=1.e-5)
    print('INSERTION REGRESSION OK',final['insertion']['samples'],'samples, legacy and all 7 counterexamples rejected',flush=True)
    return info
if __name__=='__main__':revision(D,True)
