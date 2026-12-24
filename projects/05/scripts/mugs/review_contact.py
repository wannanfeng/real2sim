"""Visual landmarks and signed angles. No control input."""
from common import *
from photo import project
from threading05 import threading
def contact_sheet():
    from PIL import Image,ImageDraw
    im=np.load(D/'topdown_left.npy',mmap_mode='r')
    for key,fr,rect,cols,scale in [('rack',[310,435,470,490,500,510,520,530,533,536,539,542,546,550,554,558,562,566,570,574,578,582,586,590,595,600,620,640,660,680,700,720,740,760,780,805],(243,156,356,261),6,2),('swing',range(574,795,3),(262,190,329,258),10,2),('lift',[0,50,100,120,130,140,155,165,175,180,190,200,210,220,230,240,250,280],(252,68,480,272),3,1)]:
        l,t,r,b=rect;w,h=(r-l)*scale,(b-t)*scale
        pic=Image.new('RGB',(w*cols,h*((len(fr)+cols-1)//cols)))
        for m,n in enumerate(fr):
            a=Image.fromarray(im[n,t:b,l:r]).resize((w,h))
            ImageDraw.Draw(a).text((3,1),str(n),fill='yellow')
            pic.paste(a,((m%cols)*w,(m//cols)*h))
        pic.save(ROOT/f'logs/{key}.png')
def stats(f):
    p=np.load(f/'substeps.npz')['pose'];m=matrices(p[:,:3])
    # Cup displacement relative to an oriented peg frame. Axe p along peg, z projection orthogonal to it in the vertical plane.
    u=pegs()[0];axis=u[1]-u[0];axis/=np.linalg.norm(axis)
    normal=np.array([0.,1.,0.])
    down=np.cross(normal,axis)
    p1=m[:,0].transpose(0,2,1)@(m[:,1]@np.array([0,0,41.])+(p[:,1,:3]-p[:,0,:3])*1e3-u[0]@m[:,0].transpose(0,2,1))[...,None]
    p1=p1[:,:,0]
    center=np.degrees(np.arctan2(p1@normal,p1@down))
    q=threading(p,1)
    c=m[:,1]@np.array([0,0,95]);top=p[:,1,:3]*1e3+c
    uv=project(top)-project(p[:,1,:3]*1e3)
    az=np.rad2deg(np.arctan2(uv[:,0],-uv[:,1]))
    pose=m[:,0].transpose(0,2,1)@m[:,1];ori=np.degrees(np.arctan2(pose[:,1,2],-pose[:,2,2]))
    return np.stack([np.arange(len(p))/16.,np.mod(np.degrees(np.arctan2(m[:,0,1,0],m[:,0,0,0])),360),center,az,ori,*project(p[:,1,:3]*1e3).T,*project(top).T,q['depth'][:,0]],1)
if __name__=='__main__':
    contact_sheet()
    x=stats(ROOT/'prior/final')
    print('frame rack_yaw com_swing_deg image_az orientation uvfoot uvrim depth')
    print(x[(np.array([0,125,165,180,224,240,345,465,510,530,535,541,545,550,555,560,565,570]+list(range(574,648,2))+[675,700,760,780,800,886,930,983])*16)].round(1))
