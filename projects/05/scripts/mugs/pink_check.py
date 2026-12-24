"""Secondary inspection of settling. The unobscured inner rim is dark in the real top camera."""
from common import *
from photo import project
def check():
    source=D/'pink_roi.npy'
    if not source.exists():np.save(source,np.load(D/'topdown_left.npy',mmap_mode='r')[955:984,192:225,265:303,:])
    rgb=np.load(source).astype(float)
    y,x=np.mgrid[192:225,265:303]
    w=np.clip((113-rgb[:,:,:,1])/35,0,1)
    real=np.stack([(w*k).sum((1,2))/w.sum((1,2))for k in (x,y)],1)
    rec=dict(real_span_px=np.ptp(real,0),real_rim=real)
    for folder in ['prior/final','outputs/q16','outputs/q20','outputs/q21','outputs/tail','outputs/final']:
        f=ROOT/folder
        if not f.exists():continue
        x=np.load(f/'substeps.npz')
        p=x['pose'][:,2];v=x['vel'][:,2]
        uv=project(p[955*16:984*16:16,:3]*1e3+matrices(p[955*16:984*16:16])@[0,0,95])
        end=np.flatnonzero((np.linalg.norm(v[:,:3],axis=1)>1e-3)|(np.linalg.norm(v[:,3:],axis=1)>.025))[-1]/16
        rec[folder]=dict(span_px=np.ptp(uv,0),uv=uv,last_detectable_speed_frame=end,last_frame=(len(p)-1)/16)
        if folder.endswith('tail'):np.save(f/'actions.npy',np.load(f/'states.npz')['commands'])
    dump(ROOT/'outputs/pink_review.json',rec)
    return rec
if __name__=='__main__':check()
