from base20 import *
from scipy.optimize import least_squares
from scipy.interpolate import CubicSpline
def extrinsic():
    prior=load(J/'station.json')['desk_cameras']['C']
    base=np.asarray(prior['world_to_camera_R'])
    def extr(x):
        return dict(R=Rot.from_rotvec(x[:3]).as_matrix()@base,eye_mm=x[3:])
    def residual(x):
        E=extr(x)
        v=[165,175,190,210,230,250]
        left=world(np.c_[[132.5,128.5,125.5,119.5,114.5,109.5],v],0,E)[:,0]-3
        right=world(np.c_[[491.5,494.5,499.5,506.5,512.5,518.5,525.5,531.5,537.5],v+[270,290,310]],0,E)[:,0]-1197
        center=world([[313,165],[315,250],[318,331]],0,E)[:,0]-600
        far=world([[167,151.5],[215,149.5],[302,147.5],[355,146.5],[462,144.5]],0,E)[:,1]-610
        near=world([[167,349.5],[253,346.5],[320,344.5],[405,341.5],[482,337.5]],0,E)[:,1]
        return np.r_[left,right,center,far,near,x[:3]*280]
    r=least_squares(residual,np.r_[0.,0.,0.,prior['eye_mm']],loss='soft_l1',f_scale=2.)
    E=extr(r.x);E['edge_rmse_mm']=np.sqrt(np.mean(r.fun[:-3]**2))
    return E
E=extrinsic()
def pose(points):
    a,b=world(points,30,E)[:,:2]
    return np.r_[(a+b)/2,np.degrees(np.arctan2(*(b-a)[::-1])),np.linalg.norm(b-a)]
# Plate ends on the top face. All frames after the first are reserved for evaluation.
ends={0:[[179.5,208.3],[259.1,187.2]],190:[[181.0,235.6],[261.6,201.5]],201:[[193.0,247.1],[272.6,223.1]],252:[[202.8,254.4],[291.8,244.7]],336:[[208.1,251.7],[296.4,245.0]],346:[[236.,239.8],[323.,251.0]],415:[[260.,222.3],[340.,255.3]],595:[[272.,216.],[347.,246.4]],693:[[264.,219.5],[337.,250.1]]}
# Cable centreline from strip exit to strain relief on the unplugged terminal. Depth at exit > deck.
uv={0:[[261,190],[270,189.5],[280,192],[289,198],[295,210],[298,225],[298,244],[294,263],[286,276],[276,285],[261,290],[247,288],[237,282],[229,272]],
252:[[292,246],[304,247],[314,253],[321,265],[324,281],[320,301],[313,318],[303,333],[292,344],[278,348],[265,346],[252,340],[244,328],[240,313]],
415:[[339,257],[347,262],[354,271],[356,282],[354,297],[348,311],[339,323],[328,334],[315,342],[300,348],[285,349],[274,347],[262,338],[256,325],[255,311],[256,300]],
693:[[336,252],[344,258],[350,268],[352,282],[349,297],[344,309],[335,321],[324,333],[311,342],[298,347],[284,349],[272,345],[263,338],[257,325],[255,311],[257,300]]}
# The first frame is obscured at the terminal. Use pre-contact frame 149 in the same stationary prefix.
tip={0:[[229,272],[222,263]],252:[[240,313],[238,299]],415:[[256,300],[259,286]],693:[[257,300],[259,286]]}
def xyz(keys,n):
    pix=keys[n];xyz=world(pix,4,E)
    xyz[:3]=world(pix[:3],[15,10,6],E)
    return xyz
def resample(x,n=LINKS):
    d=np.r_[0,np.cumsum(np.linalg.norm(np.diff(x,axis=0),axis=1))]
    u=CubicSpline(d,x,axis=0)(np.linspace(0,d[-1],n+1))
    return u
if __name__=='__main__':
    print(E)
    for i,pts in ends.items():print(i,pose(pts).round(1))
    for n in uv:
        a=xyz(uv,n)
        print(n,'endpoints',a[[0,-1]].round(1),'length',np.linalg.norm(np.diff(a,axis=0),axis=1).sum().round(1),'terminal',world(tip[n],12,E).round(1))
    print('adapter',world([[437.5,171.9]],26,E))
    for i in [0,1,PLUG]:
        x,t,c=mesh(i);print(i,x.shape,t.shape,x.min(0),x.max(0))
def calibrate():
    ex=extrinsic();dump(HERE/'camera.json',ex)
    s=pose(ends[0]);ang=s[2]
    u=np.r_[np.cos(np.deg2rad(ang)),np.sin(np.deg2rad(ang))]
    entry=s[:2]+140*u
    points=xyz(uv,0)
    points=np.vstack([np.r_[entry,14.],points[1:]])
    points[-1,2]=12
    fitted=resample(points)
    fitted[:,2]=4.1;fitted[:3,2]=[14.,8.,4.3];fitted[-2:,2]=[6.,12.]
    plug_vec=world(tip[0],12,E)[1,:2]-world(tip[0],12,E)[0,:2]
    plug_vec/=np.linalg.norm(plug_vec)
    plug_ang=np.degrees(np.arctan2(plug_vec[1],plug_vec[0]))
    layout=dict(strip=[*s[:2],15.28,ang],adapter=[*world([[437.5,171.9]],26,E)[0,:2],13.32,24.5],
                wire=fitted,plug=[*(points[-1,:2]+27*plug_vec),11.8,plug_ang])
    dump(HERE/'layout.json',layout)
    dump(D/'anchors.json',dict(ends=ends,strip={n:pose(p)for n,p in ends.items()},wire_uv=uv,wire={n:resample(xyz(uv,n),100)for n in uv},
        terminal_uv=tip,terminal={n:world(tip[n],12,E)[1,:2]for n in tip},camera=E))
    print('fit',fitted.round(1),layout['strip'],layout['adapter'],layout['plug'])
if __name__=='__main__':calibrate()
