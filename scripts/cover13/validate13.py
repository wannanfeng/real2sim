"""Offline verification. This module never starts Kit."""
from base13 import *
from evaluate13 import evaluate
from motion import commands
import subprocess,hashlib
def same(a,b,n=None):
    for key in ['pose','velocity','imp']:
        aa=np.load(a/'substeps.npz')[key];bb=np.load(b/'substeps.npz')[key]
        end=None if n is None else n*8+1
        np.testing.assert_array_equal(aa[:end],bb[:end])
    np.testing.assert_array_equal(np.load(a/'states.npz')['commands'][:n],np.load(b/'states.npz')['commands'][:n])
def intervention(folder):
    common=folder/'final';other=folder/'open'
    same(common,other,958)
    u=np.load(common/'states.npz');v=np.load(other/'states.npz')
    r,c=np.where(u['commands']!=v['commands'])
    assert min(r)>=958 and max(r)<1054 and set(c)=={13}
    t=np.load(common/'track.npz');w=np.load(other/'track.npz')
    assert np.array_equal(t['covered'][-1],[False,False,False])
    assert np.array_equal(w['covered'][-1],[False,False,True])
    assert not w['dual'][959:,2].any() and t['dual'][999,2]
    s=np.load(other/'substeps.npz')
    assert not np.any(s['imp'][958*8:,2,6:10]>1e-6)
    def extent(path):
        p=np.load(path/'substeps.npz')['pose'][958*8:,2,:3]
        return np.linalg.norm(p-p[:1],axis=-1).max()*1e3
    report=dict(first_changed_row=int(min(r)),last_changed_row=int(max(r)),changed_column=13,changed_rows=len(r),
      pose_velocity_impulse_identical_through=958,prefix_substeps=958*8,peak_lift_mm=[float(z['rim'][958:,2].max())for z in (t,w)],
      final_covered=[z['covered'][-1].tolist()for z in (t,w)],peak_motion_mm=[extent(x)for x in (common,other)])
    print('INTERVENTIONS',report,flush=True)
    return report
def check():
    result={}
    for tag in ['direct','measured','preload','right17','depth','clear','final','open']:
        path=D/tag
        cfg=load(path/'config.json')
        assert cfg['layout']==load(HERE/'layout.json') and cfg['params']==load(HERE/'world.json')
        recipe=load(HERE/'candidates.json').get(tag) if tag not in ['final','open'] else load(HERE/'recipe.json')
        assert cfg['adapter']==recipe
        expected=commands(tag,recipe)[1]
        np.testing.assert_allclose(expected,np.load(path/'states.npz')['commands'],rtol=1e-9,atol=1e-10)
        new=evaluate(path,False);saved=load(path/'summary.json')
        assert new['ledger']==saved['ledger'] and new['accepted']==(tag in ('final','clear'))
        np.testing.assert_allclose(new['peak_drift_blocks_mm'],saved['peak_drift_blocks_mm'],atol=1e-5)
        result[tag]=new['ledger']['mismatch']
    same(D/'clear',D/'final')
    report=intervention(D)
    assert report==load(D/'intervention.json')
    from homing13 import check_home
    assert check_home(D/'home')==load(D/'home/home.json')
    assert load(D/'final/consistency.json')['online_steps']==1074
    for k in ['compare','control','detail','home/return','topdown','wrist_left','wrist_right','final/top','final/profile','final/wide','final/wrist']:
        f=D/(k+'.mp4')
        data=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames','-show_entries','stream=nb_read_frames,avg_frame_rate','-of','json',str(f)]))['streams'][0]
        assert data['avg_frame_rate']=='30/1' and int(data['nb_read_frames'])==(145 if k=='detail' else 139 if k=='home/return' else 1075),f
    assert (D/'review.html').stat().st_size>(D/'compare.mp4').stat().st_size
    print('COVER CHECK OK | 54 cells | 8592 substeps | mismatches',result)
if __name__=='__main__':check()
