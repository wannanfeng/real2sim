"""Measure optical landmarks in the original video. Reference-only, never imported by the world."""
from common import *
from scipy.ndimage import map_coordinates,gaussian_filter
from scipy.optimize import least_squares
from scipy.signal import find_peaks
from photo import project
def rgb(name):return np.load(D/f'{name}_left.npy',mmap_mode='r')
def region(name):
    if (D/'optical_rgb.npz').exists():
        return np.load(D/'optical_rgb.npz')[name]
    return optical_inputs()[name]
def optical_inputs():
    return dict(peg=rgb('topdown')[300:761,160:193,313:341,2],
                foot=rgb('topdown')[580:760,205:253,280:313],
                wrist_left=rgb('wrist_left')[636:760,40:133,552:578],
                wrist_right=rgb('wrist_right')[505:605,70:240,220:390])
def peg():
    # #6 is the unobstructed highest tip on the right after relocation. Estimate colour-edge centre column by column.
    X=region('peg').astype(float)
    vals=[]
    for threshold in [130,138,145]:
        w=np.clip(threshold-X,0,100)
        y=np.arange(33)[None,:,None];w[np.abs(y-w.argmax(1)[:,None])>3]=0
        v=160+np.sum(y*w,axis=1)/np.maximum(.1,w.sum(axis=1))
        a,b=np.polyfit(np.arange(313,341)-325,v.T,1)
        sd=(v-a[:,None]*(np.arange(313,341)-325)).std(1)
        angle=np.degrees(np.arctan(-a))
        yaw=np.linspace(154,210,561)
        pts=project((pegs()[5]@Rot.from_euler('z',yaw,degrees=True).as_matrix().transpose(0,2,1)+[588,312,0]).reshape(-1,3)).reshape(-1,2,2)
        d=pts[:,1]-pts[:,0]
        ang=np.degrees(np.arctan2(-d[:,1],d[:,0]))
        vals.append(np.c_[np.interp(angle,ang,yaw),angle,sd,b])
    return np.stack(vals)
def disk(im):
    # Fit the free outer arc, ignoring the occluded sector facing the arm.
    ang=np.r_[np.arange(-70,-37,2),np.arange(-12,142,2)]
    s,c=np.sin(np.deg2rad(ang)),np.cos(np.deg2rad(ang))
    radius=np.arange(46,62,.5)
    x=305+c[:,None]*radius;y=160+.97*s[:,None]*radius
    chroma=im[:,:,0].astype(float)-im[:,:,2]
    v=map_coordinates(chroma,[y-70,x-220],order=1)
    dx=v[:,:-4]-v[:,4:];ix=np.argmax(dx,1)+2
    m=dx.max(1)>12
    u=np.c_[x[np.arange(len(ix)),ix],y[np.arange(len(ix)),ix]][m]
    def err(p):
        return np.r_[np.linalg.norm((u-p[:2])/[1,.97],axis=1)-p[2],p[2]-54]
    return least_squares(err,[305,160,54],loss='soft_l1',f_scale=1.).x
def grain():
    I=region('wrist_right')
    C=np.array([disk(x)for x in I]);angles=np.arange(-10,34,.25)
    result=[]
    for amin,amax in [(11,52),(16,47),(14,78)]:
        phi=np.arange(amin,amax)
        xy=np.deg2rad(angles[:,None,None]+phi[None,:,None]);r=np.arange(31,50)
        coords=np.stack([.97*np.sin(xy)*r,np.cos(xy)*r])
        def patch(im,p):
            roi=im[43:154,21:151,:].astype(float)
            # First two channels retain a dark knot at r~45 px. Remove the common brightness.
            z=.45*roi[:,:,0]+.55*roi[:,:,1]
            x=map_coordinates(z,coords+np.array([p[1]-113,p[0]-241])[:,None,None,None],order=1)
            x=x.reshape(len(angles),-1);x-=x.mean(1,keepdims=True)
            return x/np.maximum(.001,np.linalg.norm(x,axis=1,keepdims=True))
        ref=patch(np.median(I[8:24],axis=0),np.median(C[8:24],axis=0))[40]
        traces=[]
        for n,im in enumerate(I):
            val=patch(im,C[n])@ref
            traces.append([-angles[np.argmax(val)],val.max()])
        result.append(traces)
    return np.asarray(result),C
def foot():
    x=region('foot').astype(float)
    r,g,b=x.transpose(3,0,1,2)
    yy,xx=np.mgrid[205:253,280:313]
    vals=[]
    for bound in [156,162,168]:
        a=np.maximum(0.,b-bound)**1.1*np.clip((b-r-36)/24,0,1)*(((xx-306)**2/27**2+(yy-226)**2/24**2<1.05)|(yy<235))*np.clip((xx-285)/7.,0,1)
        total=np.maximum(1,a.sum((1,2)))
        vals.append(np.c_[(a*xx).sum((1,2))/total,(a*yy).sum((1,2))/total,total])
    return np.asarray(vals)
def observe():
    if not (D/'optical_rgb.npz').exists():np.savez_compressed(D/'optical_rgb.npz',**optical_inputs())
    p=peg();r,c=grain();s=foot()
    # A second, independent projected extent. A vanishing dark rim is a visibility limit, not a zero opening.
    v=region('wrist_left').astype(float)
    rim=np.median(((v[:,:,:,1]<99)&(v[:,:,:,2]<69)).sum(1),axis=1)
    np.savez_compressed(D/'optical.npz',peg=p,grain=r,center=c,foot=s,rim=rim)
    for n in [510,520,530,532,533,534,535,536,537,538,539,540,541,542,545,550,555,560,565,570,575,580,590,600]:
        t=n-505;a=p[:,n-300,0]
        print(n,'angle',a.round(1),'delta',round(float(a[1]-np.median(p[1,200:230,0])),2),'base',c[t].round(1),'grain',r[:,t,0],r[:,t,1].round(2))
    for j in range(3):
        a=s[j,:,1];k=find_peaks(a,distance=19,prominence=2)[0]
        m=find_peaks(-a,distance=19,prominence=2)[0];print('swing',k+580,a[k].round(2),m+580,a[m].round(2),a[130:].std())
if __name__=='__main__':observe()
