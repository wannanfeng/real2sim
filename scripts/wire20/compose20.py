"""Synchronized original videos, Isaac RTX render products, and explicitly labelled diagnostics."""
from base20 import *
from keys20 import active,station
from compose import Image,ImageDraw,reader,writer,text,label,ExitStack,BG,LINE,INK,MUTED,MINT,GOLD,BLUE,RED
from metrics20 import STAGES
from inspect20 import angles
from functools import lru_cache
PICS=[0,149,190,201,213,252,275,310,346,356,415,470,490,520,566,583,598,625,658,693]
N=694
def stage(n):return next(row[1]for row in STAGES if row[2]<=n<=row[3])
def heading(g,w,n,title,last=693,extra=None):
    text(g,16,28,'ROBODOJO   /   20   ·   #238',MINT,21)
    text(g,w/2,28,title,INK,23,'mm')
    text(g,w-16,28,extra or f'Frame  {n:03} / {last}    ·    {n/30:05.2f} s',MUTED,19,'rm')
    g.line((16,54,w-16,54),fill=LINE,width=2)
def legend(g,w,h,n,info,last=693):
    g.line((16,h-35,w-16,h-35),fill=LINE,width=3)
    g.line((16,h-35,16+(w-32)*n/last,h-35),fill=MINT,width=3)
    text(g,16,h-17,info,MUTED,16)
    text(g,w-16,h-17,'SE3 Labs   ·   CC BY 4.0     /     I2RT YAM    ·    MIT     /     Isaac Sim    ·    PhysX 240 Hz',MUTED,15,'rm')
def reads(root,k):
    return dict(np.load(root/k/'metrics.npz'))
def six(im,g,views,names):
    for k,(title,pic)in enumerate(zip(names,views)):
        x,y=14+(k%3)*620,94+(k//3)*379
        label(g,x,y-20,title,[GOLD,MINT,BLUE][k%3]);im.paste(pic,(x,y))
def status(t,n):
    a,b=map(int,t['grip'][n])
    if a and b:return 'Handover'
    if a:return 'Left grip'
    if b:return 'Right grip'
    if t['seated'][n]:return 'In socket 3'
    return 'Free'
def compare(f,dst):
    frames=dst/'frames';frames.mkdir(exist_ok=True)
    maps=dict(np.load(J/'rays.npz'));t=dict(np.load(f/'metrics.npz'))
    w,h=608,342;width,height=1876,936
    with ExitStack() as stack:
        read=lambda name,w=w,h=h:stack.enter_context(reader(name,w,h))
        real=read(D/'topdown.mp4');wl=read(D/'wrist_left.mp4');wr=read(D/'wrist_right.mp4')
        top=read(f/'top.mp4');wide=read(f/'wide.mp4');hand=read(f/'wrist.mp4',1280,720);profile=read(f/'profile.mp4')
        emit=stack.enter_context(writer(dst/'compare.mp4',width,height))
        for n in range(N):
            im=Image.new('RGB',(width,height),BG);g=ImageDraw.Draw(im);j=active(n);side=['Left wrist','Right wrist'][j]
            heading(g,width,n,'Unpowered strip and adapter    /    '+stage(n))
            m=maps[['wrist_left','wrist_right'][j]]
            sim=Image.fromarray(np.asarray(hand())[m[:,:,1],m[:,:,0]]).resize((w,h),Image.Resampling.BILINEAR)
            pics=[real(),top(),wide(),[wl(),wr()][j],sim,profile()]
            near={'Cable':'Strip and cable','Pass':'Handover','Lift':'Right-hand pickup','Socket':'Left hand and socket','Detail':'Socket 3 detail'}[station(n)]
            six(im,g,pics,['Real    /    Overhead','Sim    /    Calibrated overhead','Sim    /    Both arms','Real    /    '+side,'Sim    /    '+side,'Sim    /    '+near])
            for k,(key,val)in enumerate([('Strip yaw',f'{t["yaw"][n]:+.1f}°'),('End drift',f'{t["displacement"][n,PLUG]:.1f} mm'),
                 ('Adapter',status(t,n)),('Min depth',f'{t["depth"][n].min():.1f} mm' if n>=550 and t['depth'][n].min()>0 and t['nearest'][n]==3 else 'Outside')]):
                x=14+k*465
                g.rounded_rectangle((x,828,x+452,884),8,fill='#15313f',outline=LINE,width=2)
                text(g,x+18,855,key,MUTED,19);text(g,x+429,855,val,MINT,22,'rm')
            legend(g,width,height,n,'Corrected simulation · Real depth unknown · Stage views and rear detail')
            if n in PICS:im.save(frames/f'compare_{n:04}.jpg',quality=94)
            emit(im)
    print('COMPARE OK',dst,flush=True)
def cable(root):
    frames=root/'frames';frames.mkdir(exist_ok=True)
    w,h=608,342;width,height=1876,936
    E=load(HERE/'camera.json');rec=load(D/'real.json')
    seq=['final','soft','stiff','skip']
    data=[reads(root,k)for k in seq];p=np.load(root/'final/states.npz')['pose']
    uv=project(data[0]['wire'],E).reshape((N,-1,2));tip=project(p[:,PLUG,:3]*1000,E)
    with ExitStack() as stack:
        read=lambda name,w=w,h=h:stack.enter_context(reader(name,w,h))
        real=read(D/'topdown.mp4',640,360);clips=[read(root/k/'cable.mp4') for k in seq]
        emit=stack.enter_context(writer(root/'cable.mp4',width,height))
        for n in range(N):
            im=Image.new('RGB',(width,height),BG);g=ImageDraw.Draw(im)
            heading(g,width,n,'Cable and free end    /    '+stage(n))
            raw=real().crop((82,138,476,360)).resize((w,h),Image.Resampling.BICUBIC)
            photo=raw.copy();d=ImageDraw.Draw(photo)
            def scale(v):return (np.array(v)-[82,138])*[w/394,h/222]
            line=list(map(tuple,scale(uv[n])))
            d.line(line,fill='#0d3b44',width=5,joint='curve');d.line(line,fill=MINT,width=3,joint='curve')
            x,y=scale(tip[n]);d.ellipse((x-5,y-5,x+5,y+5),fill=MINT,outline=BG,width=2)
            if n==149 or (n and str(n)in rec['wire_uv']):
                key=str(0 if n==149 else n)
                d.line(list(map(tuple,scale(rec['wire_uv'][key]))),fill='#f17e35',width=3,joint='curve')
            six(im,g,[raw,photo]+[r() for r in clips],['Real    /    Overhead crop','Overlay    /    Simulation in cyan','Sim    /    Selected stiffness','Sim    /    Bending stiffness × 0.1','Sim    /    Bending stiffness × 2','Sim    /    Lift left wrist, skip first push'])
            for i,k in enumerate(['Selected','Softer','Stiffer','Skip push']):
                x=14+i*465;t=data[i]
                g.rounded_rectangle((x,828,x+452,884),8,fill='#15313f',outline=LINE,width=2)
                text(g,x+16,855,k,MUTED,19);text(g,x+430,855,f'End drift    {t["displacement"][n,PLUG]:.1f} mm',MINT,19,'rm')
            legend(g,width,height,n,'Orange marks annotated frames. Same start, identical actions across stiffness tests.')
            if n in PICS:im.save(frames/f'cable_{n:04}.jpg',quality=94)
            emit(im)
    print('CABLE OK',flush=True)
def quad(root,probe=False):
    width,height=1536,1002;w,h=744,418
    frames=root/'frames';frames.mkdir(exist_ok=True)
    if probe:
        keys=['near','near_above','touch','above'];names=['Touch cable exit','Same path, raised','Touch midpoint','Same path, raised']
        src='bench.mp4';film='intervention';count=151
        tracks=[]
        for k in keys:
            z=np.load(root/k/'probe.npz');p=z['pose'][::8,:,:3]*1000
            tracks.append(np.linalg.norm(p-p[:1],axis=2))
    else:
        keys=['raw','state','pass','final'];names=['Leader commands','Follower joints','Push and handover','Add wrist alignment']
        src='profile.mp4';film='controls';count=N;tracks=[reads(root,k) for k in keys]
    with ExitStack() as stack:
        clips=[stack.enter_context(reader(root/k/src,w,h))for k in keys]
        emit=stack.enter_context(writer(root/(film+'.mp4'),width,height))
        for n in range(count):
            im=Image.new('RGB',(width,height),BG);g=ImageDraw.Draw(im)
            if probe:heading(g,width,n,'Does touching the cable move the strip?',extra=f'Isolated test    {n/30:.2f} s')
            else:heading(g,width,n,'Four control variants    /    '+stage(n))
            for i,read in enumerate(clips):
                x=16+(i%2)*760;y=91+(i//2)*456
                label(g,x,y-18,names[i],GOLD if i%2==0 else MINT)
                msg=(f'Strip  {tracks[i][n,0]:.1f}   ·   End  {tracks[i][n,PLUG]:.1f} mm' if probe else status(tracks[i],n))
                text(g,x+w,y-18,msg,INK,17,'rm');im.paste(read(),(x,y))
            legend(g,width,height,n,'Probe touches only cable. Right probe raised 35 mm. Drift from rest.' if probe else 'Same world and start. Fixed-angle details switch at observed events.',count-1)
            if n in ([0,60,90,111,148] if probe else [213,346,471,566,693]):im.save(frames/f'{film}_{n:04}.jpg',quality=94)
            emit(im)
    print(film,'OK',flush=True)
def homing(folder):
    width,height=1648,642
    z=np.load(folder/'states.npz');tcp=z['tcp'];d=np.linalg.norm(tcp[:,:,:3,3]-tcp[0,:,:3,3],axis=2)*1e3
    with reader(folder/'wide.mp4',800,450)as left, reader(folder/'cable.mp4',800,450)as right, writer(folder/'return.mp4',width,height)as emit:
        for n in range(663,802):
            im=Image.new('RGB',(width,height),BG);g=ImageDraw.Draw(im)
            heading(g,width,n,'Return to initial joints after withdrawal',extra=f'Frame {n}'if n<=693 else f'Sim extension    +{(n-693)/30:.2f} s')
            label(g,16,76,'Sim    /    Both arms',MINT);label(g,832,76,'Sim    /    Fixed overhead',MINT)
            im.paste(left(),(16,96));im.paste(right(),(832,96))
            text(g,16,576,f'TCP distance from start      Left {d[n,0]:.1f} mm      Right {d[n,1]:.1f} mm',INK,20)
            legend(g,width,height,n-663,'Real to F693 · 108 simulated frames added · No official score',138)
            emit(im)
if __name__=='__main__':
    folder=Path(sys.argv[1]).resolve()
    if len(sys.argv)>2:
        mode=sys.argv[2]
        if mode=='probe':quad(folder,True)
        if mode=='controls':quad(folder)
        if mode=='home':homing(folder)
        if mode=='cable':cable(folder)
        if mode=='compare':compare(folder/'final',folder)
    else:
        compare(folder,folder)
        if folder.name=='final'and (folder.parent/'soft/cable.mp4').exists():
            root=folder.parent
            quad(root,True);quad(root);cable(root);homing(root/'home')
            from review20 import page
            page(root)
