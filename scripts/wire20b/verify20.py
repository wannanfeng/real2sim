"""Offline checks for the complete experiment. No Isaac imports."""
from base20 import *
from metrics20 import evaluate
from experiments20 import controls,variants
import subprocess
def same(a,b,through):
    for fname,fields,n in [('states',['commands'],through),('substeps',['pose','velocity','imp'],through*8+1)]:
        z=np.load(a/(fname+'.npz'));y=np.load(b/(fname+'.npz'))
        for k in fields:np.testing.assert_array_equal(z[k][:n],y[k][:n])
def home(f,reference):
    same(f,reference,693)
    p=np.load(f/'substeps.npz')['pose'][693*8:,:PAD]
    q=np.load(f/'states.npz')['q']
    assert len(p)==865 and np.array_equal(q[0],q[-1])
    drift=float(np.linalg.norm(p[:,:,:3]-p[:1,:,:3],axis=-1).max()*1000)
    assert drift<1.0
    return dict(reference='frame 0 measured follower joints',recorded_through=693,simulated_only=[694,801],max_drift_mm=drift,final_joint_error=float(abs(q[0]-q[-1]).max()))
def intervention(root):
    main=root/'final';a=np.load(main/'states.npz')['commands'];rep={}
    for tag,last,cols in [('skip',145,range(6)),('open',227,[13])]:
        b=np.load(root/tag/'states.npz')['commands']
        r,c=np.where(a!=b)
        assert min(r)==last and set(c)<=set(cols)
        same(main,root/tag,last)
        rep[tag]=dict(same_through=last,changed_rows=[int(min(r)),int(max(r))],changed_columns=sorted(set(c.tolist())))
    for tag in ['soft','stiff']:
        np.testing.assert_array_equal(a,np.load(root/tag/'states.npz')['commands'])
        assert load(root/tag/'config.json')['params']==controls()[tag][1]
    for tag in ['soft','stiff','final','skip','open']:
        info=load(root/tag/'summary.json')
        rep.setdefault(tag,{}).update(dict(second_push=info['events']['second_push'],terminal_mm=info['terminal_motion_mm'],strip_mm=info['strip_peak_mm'],seated=info['events']['seated']))
    assert rep['skip']['strip_mm']<.2 and rep['final']['terminal_mm']>90
    assert rep['soft']['terminal_mm']<40 and rep['stiff']['second_push'][0] is None
    assert load(root/'open'/'summary.json')['events']['right'][0] is None
    for key in ['touch','near']:
        z=np.load(root/key/'probe.npz')
        above=np.load(root/(key+'_above' if key=='near' else 'above')/'probe.npz')
        np.testing.assert_array_equal(z['pose'][:81],above['pose'][:81])
        np.testing.assert_array_equal(z['rod'][:,:2],above['rod'][:,:2])
        for obj,k in [(z,key),(above,key+'_above' if key=='near' else 'above')]:
            p=obj['pose'];imp=obj['imp']
            touch=np.flatnonzero(imp[:,-1].max(axis=0)>1e-6)
            assert set(touch)<=set(range(2,PLUG)) and bool(len(touch))==(k==key)
            assert np.flatnonzero(imp[:,0].max(0)>1.e-6).tolist()==[len(BODIES)]
            travel=np.linalg.norm(p[...,:3]-p[:1,:,:3],axis=2)*1e3
            rep[k]=dict(contact_indices=touch.tolist(),strip_mm=float(travel[:,0].max()),terminal_mm=float(travel[:,PLUG].max()),
                        terminal_final_mm=float(travel[-1,PLUG]),peak_bend_displacement_mm=float(travel[:,2:PLUG].max()))
    assert rep['near']['strip_mm']>20 and rep['near_above']['strip_mm']<.1
    assert rep['touch']['terminal_mm']>200 and rep['above']['terminal_mm']<.1
    return rep
def check():
    from motion20 import commands
    results={}
    for tag,(mode,recipe) in list(variants().items())+[(k,(v[0],None)) for k,v in controls().items()]:
        f=D/tag
        cfg=load(f/'config.json')
        assert cfg['layout']==load(HERE/'layout.json')
        np.testing.assert_allclose(np.load(f/'states.npz')['commands'],commands(mode,recipe)[1],rtol=1.e-8,atol=1.e-9)
        m=evaluate(f,False);saved=load(f/'summary.json')
        assert m['ledger']==saved['ledger'] and m['accepted']==(tag=='final')
        results[tag]=m['ledger']['mismatch']
    assert intervention(D)==load(D/'intervention.json')
    assert home(D/'home',D/'final')==load(D/'home/home.json')
    from checks20 import revision
    revision(D)
    assert load(D/'final/consistency.json')['identical_substeps']==5544 and load(D/'final/consistency.json')['online_steps']==693
    geo=load(D/'final/geometry.json')
    assert geo['adapter_joints']==0 and geo['sdk_wall_and_entry_matched']==12
    films={'twist':164,'turn':164,'old/detail':164,'final/detail':164,'turn_test/detail':164,'withdraw/detail':164,'compare':694,'controls':694,'cable':694,'intervention':151,'home/return':139,'topdown':694,'wrist_left':694,'wrist_right':694,'final/cable':694,'final/wide':694,'final/top':694,'final/profile':694,'final/wrist':694}
    for k,frames in films.items():
        path=D/(k+'.mp4')
        v=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames','-show_entries','stream=nb_read_frames,avg_frame_rate','-of','json',str(path)]))['streams'][0]
        assert v['avg_frame_rate']=='30/1' and int(v['nb_read_frames'])==frames,k
    assert (D/'review.html').stat().st_size>(D/'compare.mp4').stat().st_size
    print('WIRE CHECK OK',results,flush=True)
if __name__=='__main__':check()
