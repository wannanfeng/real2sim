"""Actual and legacy close-ups plus true-scale slot overlays from the integrated transforms."""
from compose20 import *
from liner20 import geometry
from metrics20 import socket_metrics
from arm21 import forward
BEGIN=530
def traces(f):
    z=np.load(f/'substeps.npz');p=z['pose'];r=rotation(p)
    sm=socket_metrics(p,r)
    sm['yaw']=np.degrees(np.arctan2(-sm['relative'][:,0,0],sm['relative'][:,1,0]))
    sm['wrist']=angles(np.load(f/'states.npz')['tcp'][:,0,:3,:3])
    sm['strip']=angles(r[:,0])
    sm['step0']=int(load(f/'insertion.json')['entered']*8)
    return sm
def footprint(im,x,y,t,n,colour):
    # Orthographic outlines, equally scaled X/Y. Straight slot bounds are measured per side.
    factor=3
    crop=Image.new('RGB',(608*factor,318*factor),'#102937')
    d=ImageDraw.Draw(crop)
    def pos(u,v):
        return ((304+16.2*u)*factor,(159-16.2*v)*factor)
    i=n*8
    for slot in geometry()[2]:
        a,b,c,e=slot['wall']
        d.rectangle((*pos(a-SLOTS[2],e),*pos(c-SLOTS[2],b)),fill='#07131b',outline=BLUE,width=2*factor)
    tip=t['tips'][i]
    # Project prong shank to the straight portion just below the face if available.
    m=t['relative'][i];axis=m[:2,2]
    lines=[]
    for j in [0,1]:
        center=tip[j,:2]
        if tip[j,2]<=-1:center=center+axis*((-1-tip[j,2])/m[2,2])
        points=[pos(*(center+m[:2,:2]@[u,v])) for u,v in [(-.75,3),(.75,3),(.75,-3),(-.75,-3)]]
        d.polygon(points,fill=colour)
        lines.append(pos(*center))
    d.line([pos(0.,8.7),pos(0.,-8.7)],fill='#8aabbd',width=factor)
    d.line(lines,fill=colour,width=2*factor)
    for u,v in lines:d.ellipse([u-3*factor,v-3*factor,u+3*factor,v+3*factor],fill=BG)
    im.paste(crop.resize((608,318),Image.Resampling.LANCZOS),(x,y))
    d=ImageDraw.Draw(im)
    for offset,side,name,k in [(58,1,'Wide',1),(260,-1,'Narrow',0)]:
        text(d,x+23,y+offset,name,BLUE,19)
        text(d,x+581,y+offset,f'{-tip[k,2]:.2f} mm',colour,21,'rm')
    text(d,x+23,y+136,'Relative yaw',MUTED,18)
    text(d,x+23,y+172,f'{t["yaw"][i]:+.2f}°',colour,30)
    text(d,x+581,y+136,'Wrist yaw',MUTED,18,'rm')
    text(d,x+581,y+172,f'{t["wrist"][n]:+.1f}°',INK,22,'rm')
    text(d,x+304,y+302,'Prong cross sections' if min(t['depth'][i])>=1 else 'Tips before slot entry',INK,15,'mm')
def plot(g,n,tr,cols,names):
    x0=73;x1=592;y0=568;y1=782
    g.rounded_rectangle([14,511,622,829],10,fill='#102937')
    start=tr[0]['step0']/8
    def xy(f,val):return (x0+(f-BEGIN)/(693-BEGIN)*(x1-x0),y1-(val+1.5)*(y1-y0)/13.)
    for a in [0,5,10]:
        x,y=xy(BEGIN,a)
        text(g,x-9,y,f'{a}°',MUTED,16,'rm')
        g.line((x,y,x1,y),fill=LINE,width=2)
    for j,f in enumerate([561,595,625,656,693]):
        x,y=xy(f,-1.5)
        g.line((x,y0,x,y),fill=LINE,width=1)
        text(g,x,y+23,str(f),MUTED,16,'mm')
    for index,(t,col,name)in enumerate(zip(tr,cols,names)):
        text(g,38+index*268,537,name+'    '+f'{t["yaw"][n*8]:+.2f}°',col,21)
        pts=[xy(k/8,t['yaw'][k]) for k in range(t['step0'],len(t['yaw']))]
        g.line(pts,fill=col,width=4,joint='curve')
        if n>=start:
            x,y=xy(n,t['yaw'][n*8]);g.ellipse((x-6,y-6,x+6,y+6),fill=col,outline=BG,width=1)
    x,y=xy(n,-1.5);g.line((x,y0,x,y),fill=INK,width=2)
def create(f,dst=None,perturb=False):
    dst=dst or f;frames=dst/'frames';frames.mkdir(exist_ok=True)
    old=(f.parent/'turn_test')if perturb else D/'old'
    tr=[traces(old),traces(f)]
    w,h=608,342;width,height=1876,936
    title='Twist after seating    /    Separate load test' if perturb else 'Socket 3    /    Does the adapter twist after insertion?'
    names=['Twist','Normal']if perturb else ['Original','Revised']
    clips=['Lift 32 mm','Left wrist +4°','No added turn']if perturb else ['Real    /    Left wrist detail','Original    /    Fixed detail','Revised    /    Same camera']
    cols=[RED,MINT];stem='turn'if perturb else 'twist'
    with ExitStack()as stack:
        read=lambda path,w=w,h=h:stack.enter_context(reader(path,w,h))
        if perturb:camera=read(f.parent/'withdraw/detail.mp4')
        else:
            camera=read(D/'wrist_left.mp4',640,360)
            for _ in range(BEGIN):camera()
        views=[read(z/'detail.mp4')for z in [old,f]]
        emit=stack.enter_context(writer(dst/(stem+'.mp4'),width,height))
        for n in range(BEGIN,694):
            im=Image.new('RGB',(width,height),BG);g=ImageDraw.Draw(im)
            heading(g,width,n,title)
            left=camera()
            if not perturb:left=left.crop((112,126,528,360)).resize((w,h),Image.Resampling.BICUBIC)
            for j,(pic,name,col)in enumerate(zip([left]+[v()for v in views],clips,[GOLD]+cols)):
                x=14+620*j
                label(g,x,78,name,col);im.paste(pic,(x,99))
            label(g,14,481,'Yaw relative to strip from two-prong entry',INK)
            for j in range(2):
                x=634+620*j
                label(g,x,481,names[j]+'    /    Socket 3 plan',cols[j])
                text(g,x+584,481,'Depth',MUTED,18,'rm')
                footprint(im,x,511,tr[j],n,cols[j])
            plot(g,n,tr,cols,names)
            if perturb:msg='Same start. Add 4° after F603 and unwind after F628. The left run pulls out from F609.'
            else:msg='Blue outlines show SDK slots. Fills show simulated prongs. Socket-centered view at true angles. Real depth and exact yaw are hidden.'
            text(g,width/2,865,msg,INK,20,'mm')
            legend(g,width,height,n-BEGIN,'F530–693   ·   30 fps   ·   Curves sampled at 240 Hz   ·   Source frames on x-axis',693-BEGIN)
            if n in [530,561,562,578,580,587,595,600,615,624,650,656,665,693]:im.save(frames/f'{stem}_{n:04}.jpg',quality=95)
            emit(im)
    print(stem,'OK',flush=True)
if __name__=='__main__':
    f=Path(sys.argv[1]).resolve()
    root=Path(sys.argv[2]).resolve()if len(sys.argv)>2 else f
    create(f,root)
    if f.name=='final'and (f.parent/'turn_test/detail.mp4').exists():create(f,root,True)
