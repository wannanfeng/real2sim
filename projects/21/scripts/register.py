"""First-frame table edges, wrist RGB-D consistency and object alignment."""
from tubes import *
from scipy.optimize import least_squares
from arm21 import robot,forward,BASES
from PIL import Image, ImageDraw
from scipy.spatial import ConvexHull
prior=load(J/'station.json')['desk_cameras']['C']
base=np.asarray(prior['world_to_camera_R'])
def extr(x):
    return dict(R=Rot.from_rotvec(x[:3]).as_matrix()@base,eye_mm=x[3:])
def residual(x):
    E=extr(x)
    v=[165,175,190,210,230,250]
    left=world(np.c_[[132.5,129.5,125.5,119.5,113.5,108.5],v],0,E)[:,0]-3
    right=world(np.c_[[492.5,495.5,499.5,505.5,511.5,517.5,522.5,528.5,534.5],v+[270,290,310]],0,E)[:,0]-1197
    center=world([[313.5,165],[314,250],[314,331]],0,E)[:,0]-600
    far=world([[167,149.5],[215,148.5],[302,148.5],[355,148.5],[462,148.5]],0,E)[:,1]-610
    near=world([[167,346.5],[253,345.5],[320,345.5],[365,344.5],[482,343.5]],0,E)[:,1]
    return np.r_[left,right,center,far,near,x[:3]*280]
r=least_squares(residual,np.r_[0.,0.,0.,prior['eye_mm']],loss='soft_l1',f_scale=2.)
E=extr(r.x);E['edge_rmse_mm']=np.sqrt(np.mean(r.fun[:-3]**2))
K=lambda s:load(J/'cameras.json')['stations']['se3-labs-yam-3']['cameras'][s]['views']['left']
def ray(s,xy):
    c=K(s);m=np.array(c['K']);a=(xy-m[:2,2])/np.diag(m)[:2]
    p=a.copy()
    for _ in range(10):p+=a-lens(p,c['distortion'])
    return np.c_[p,np.ones(len(p))]
def tool_data():
    q=np.load(W/'obs.npz')['q']
    c=np.array([[.046,-.051,-.00931],[-.054,-.053,-.0047]])
    fr,fl,ts=robot(q,np.array(BASES)+c)
    return q,fr,ts
if __name__=='__main__':
    print(E,r.fun.round(2))
    for name,p,h in [('rack',[[414,184],[484,195],[481,224],[410,213]],52),('A',[[298,186],[266,187]],17),('B',[[139,222],[141,245]],17)]:
        u=world(p,h,E)
        print(name,u.round(1),u.mean(0),np.linalg.norm(u[0]-u[1]),np.rad2deg(np.arctan2(*(u[0]-u[1])[:2][::-1])))
    q,fr,ts=tool_data()
    for name,s,f,p,h in [('R','right',150,[[289,331],[275,62]],17),('L','left',921,[[251,71],[267,323]],17)]:
        cp=fr[s+'_camera'][f];v=ray('wrist_'+s,p)@cp[:3,:3].T;o=cp[:3,3]*1000
        print(name,'from FK',o+v*((h-o[2])/v[:,2])[:,None],ts[s][f,:3,3]*1000)
    dump(HERE/'camera.json',E)
