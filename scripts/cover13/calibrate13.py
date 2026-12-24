"""First-frame registration using table edges only. Sparse RGB evidence is recorded separately."""
from base13 import *
from scipy.optimize import least_squares
def calibrate():
    prior=load(J/'station.json')['desk_cameras']['C']
    base=np.asarray(prior['world_to_camera_R'])
    def extr(x):
        return dict(R=Rot.from_rotvec(x[:3]).as_matrix()@base,eye_mm=x[3:])
    def residual(x):
        E=extr(x)
        v=[165,175,190,210,230,250]
        left=world(np.c_[[130.5,126.5,124.5,118.5,112.5,106.5],v],0,E)[:,0]-3
        right=world(np.c_[[493.5,496.5,500.5,506.5,512.5,518.5,523.5,529.5,535.5],v+[270,290,310]],0,E)[:,0]-1197
        center=world([[314,165],[313,250],[313,331]],0,E)[:,0]-600
        far=world([[167,150.5],[215,150.5],[302,150],[355,150],[462,150.5]],0,E)[:,1]-610
        near=world([[167,351.5],[253,351.5],[320,351.5],[405,350.5]],0,E)[:,1]
        return np.r_[left,right,center,far,near,x[:3]*280]
    r=least_squares(residual,np.r_[0.,0.,0.,prior['eye_mm']],loss='soft_l1',f_scale=2.)
    E=extr(r.x);E['edge_rmse_mm']=np.sqrt(np.mean(r.fun[:-3]**2));print(E)
    top_px=[[285.1,195.4],[342.1,232.5],[382.8,225.6]]
    block_px=[[286.7,165.5],[341.0,201.0],[381.5,189.5]]
    top_xy=world(top_px,104,E)
    block_xy=world(block_px,11,E)
    # Rendered footprint and cube faces are symmetric about rotations of 90 degrees.
    layout=np.c_[np.r_[top_xy,block_xy][:,:2],[.35]*3+[10.35]*3,[0,0,0,-24,13,30]].round(2)
    print(layout)
    dump(HERE/'camera.json',E);dump(HERE/'layout.json',layout)
    q=np.load(W/'obs.npz')['q']
    from arm21 import forward
    T,F=forward(q,load(HERE/'world.json')['offset'])
    for n,j,i in [(105,0,0),(268,1,1),(435,1,2),(165,0,3),(362,1,4),(495,1,5),(650,0,3),(820,1,4),(983,1,5)]:
        p=T[n,j,:3,3]*1000
        print(n,'tcp',p.round(1),'pad center',(p-12*T[n,j,:3,2]).round(1),'axis along grasp',np.dot(T[n,j,:2,0],p[:2]-layout[i,:2]).round(1))
    from PIL import Image,ImageDraw
    raw=np.load(W/'topdown_left.npy',mmap_mode='r')[0]
    im=Image.fromarray(raw).resize((1920,1080));g=ImageDraw.Draw(im)
    from scipy.spatial import ConvexHull
    for i,p in enumerate(layout):
        v,t,c=mesh(i)
        uv=project(v@Rot.from_euler('z',p[3],degrees=True).as_matrix().T+p[:3],E)
        idx=list(ConvexHull(uv).vertices)
        g.line([tuple(uv[k]*3+1)for k in idx+[idx[0]]],fill='#ff4d78',width=2)
    im.crop((710,410,1300,810)).save(D/'initial_overlay.png')
    dump(D/'alignment.json',dict(evidence='topdown_left frame 0. Cup base centers, visible block centers. Yaw is approximate modulo 90 degrees.',cup_top_uv=top_px,block_uv=block_px,pose_mm_deg=layout,sdk_dimensions_mm={OBJECTS[i]:np.ptp(mesh(i)[0],axis=0) for i in range(6)},camera=E))
if __name__=='__main__': calibrate()
