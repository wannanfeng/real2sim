"""Independent sparse measurements. Generate from the real recording only, before state comparison."""
from base13 import *
from arm21 import forward,TRAVEL
from scipy.ndimage import label,center_of_mass
from PIL import Image,ImageDraw
def measure():
    z=np.load(W/'obs.npz')
    q=z['q'];a=z['a'];raw=np.load(W/'raw.npz');cfg=load(HERE/'world.json')
    top=np.load(W/'topdown_left.npy',mmap_mode='r')
    T,F=forward(q,cfg['offset']);E=load(HERE/'camera.json')
    assert np.isfinite(q).all() and np.isfinite(a).all() and len(q)==1075
    assert np.max(abs(z['t']-np.arange(1075)/30))<2e-6
    assert all(np.all(np.diff(raw[s+'_timestamp'])>0)for s in ['left','right'])
    timing=dict(frames=len(q),max_clock_residual_s=max(abs(z['t']-np.arange(1075)/30)),robot_hz=30,
                raw_samples={s:len(raw[s+'_timestamp'])for s in ['left','right']},max_raw_gap_ms={s:max(np.diff(raw[s+'_timestamp']))*1000 for s in ['left','right']})
    # Cup closed-end centres marked on frames where the top is unobstructed. Only static supports.
    landmarks={0:[[285.1,195.4],[342.1,232.5],[382.8,225.6]],215:[[287.5,151.0],[342.1,232.5],[382.8,225.6]],
               410:[[287.5,151.0],[342.0,183.8],None],578:[[287.5,151.0],[342,183.8],[385.5,176.0]],
               748:[None,None,[385.5,176.0]],824:[[275.5,208.8],None,[385.5,176.0]],
               950:[[275.5,208.8],[348.0,237.0],None],1074:[[275.5,208.8],[348.0,237.0],None]}
    cups=[]
    for n,pixels in landmarks.items():
        for i,p in enumerate(pixels):
            if p is None:continue
            cups.append(dict(frame=n,object=CUPS[i],uv=p,xy_mm=world([p],104,E)[0,:2],source='topdown_left · closed end on stationary inverted cup'))
    # Independent before/after block tracking. The 3x3 colour samples identify occlusion by yellow.
    blocks=[];rgbseq=np.empty((len(top),3,3))
    for i,(x,y) in enumerate([(287,165),(341,201),(381,190)]):
        rgbseq[:,i]=top[:,y-1:y+2,x-1:x+2].mean(axis=(1,2))
        for n in ([0,70,690,748,824,930,1074],[0,70,215,885,930,1074],[0,70,215,1055,1074])[i]:
            r,g,b=top[n,y-7:y+8,x-7:x+8].astype(float).transpose(2,0,1)
            mask=[(b-r>48)&(g-r>24),(b-r>34)&(g-r>20),(g-b>22)&(g-r>2)&(r<132)][i]
            lab,num=label(mask)
            selected=lab[7,7];assert selected>0,(n,i)
            v,u=center_of_mass(lab==selected)
            p=np.array([u+x-7,v+y-7])
            blocks.append(dict(frame=n,object=BLOCKS[i],uv=p,xy_mm=world([p],11,E)[0,:2],source='topdown_left · visible component centroid'))
    np.save(D/'top_colors.npy',rgbseq)
    # #1074 last cup is hidden in topdown. Use only qualitative wrist evidence
    # (partial arc touches the image border), no point target attributed to it.
    grasp=[[0,106,125,170],[1,267,296,368],[1,433,452,499],[0,650,672,716],[1,815,847,896],[1,978,1000,1044]]
    events=[];wr=[np.load(W/f'wrist_{s}_left.npy',mmap_mode='r') for s in ('left','right')]
    for k,(j,b,p,e) in enumerate(grasp):
        t=T[:,j,2,3]*1000;g=q[:,7*j+6]*TRAVEL*2e3
        assert abs((t[b:e].argmax()+b)-p)<=1
        events.append(dict(cup=CUPS[k%3],block=BLOCKS[k%3],arm=['left','right'][j],
          kind='cover' if k<3 else 'reveal',grip_frame=b,peak_tcp_frame=p,opening_frame=e,
          tcp_rise_mm=t[p]-t[b],nominal_follower_gap_mm=np.median(g[b+5:e-5]),
          nominal_leader_gap_mm=np.median(a[b+5:e-5,7*j+6])*TRAVEL*2e3,
          wrist='wrist_'+['left','right'][j]+'_left',uncertainty='Grip and opening ±4 frames by follower aperture and wrist RGB. TCP peak is not an object height measurement.'))
    # Cross-check the inherited link-3 LED landmark against this recording.
    led=np.array([-12.47654,39.30526,39.17343])*.001
    tracks=[]
    for j in range(2):
        M=F[:,6+5*j]
        uv=project((M[:,:3,:3]@led+M[:,:3,3])*1e3,E)
        diffs=[]
        for n in range(0,len(q),3):
            x,y=np.rint(uv[n]).astype(int)
            if not(15<x<625 and 15<y<345):continue
            r,g,b=top[n,y-13:y+14,x-13:x+14].astype(int).transpose(2,0,1)
            v,u=np.nonzero((g>133)&(g-r>=30)&(g-b>=5))
            if len(v)<2 or len(v)>70:continue
            diffs.append([x-13+u.mean()-uv[n,0],y-13+v.mean()-uv[n,1]])
        assert len(diffs)>15
        tracks.append(dict(side=j,gate_px=13,samples=len(diffs),median_residual_px=np.median(diffs,axis=0),median_error_px=np.median(np.linalg.norm(diffs,axis=1))))
    # Stereo depth consistency on the plane at the original cup locations.
    depth=np.load(W/'topdown_depth.npy',mmap_mode='r')
    deps=[]
    for rec in cups[:3]:
        x,y=np.rint(rec['uv']).astype(int)
        dep=depth[0,y-3:y+4,x-3:x+4];dep=dep[dep>0]
        ref=(np.array(E['R'])@(np.r_[rec['xy_mm'],104]-E['eye_mm']))[2]
        deps.append(dict(id=rec['object'],z_optical_model_mm=ref,z_optical_stereo_mm=float(np.median(dep))if len(dep)else None))
    dump(D/'real.json',dict(timing=timing,events=events,cups=cups,blocks=blocks,led=tracks,top_stereo=deps,unknown=['last cup XY at 1074','absolute force','motion of hidden blocks','rotation about the cup axis']))
    print('MEASURED',len(cups),len(blocks),timing,tracks,deps)
if __name__=='__main__':measure()
