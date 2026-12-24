"""Frame-locked real RGB and RTX films, sampled at 30 Hz with no time warping."""
from base13 import *
from compose import Image,ImageDraw,reader,writer,text,label,ExitStack,BG,LINE,INK,MUTED,MINT,GOLD,BLUE,RED
from evaluate13 import STAGES
from render_keys import active
COLS=['#82a6ff','#59d8f4','#85df91']
SHORT=['Dark blue','Light blue','Green']
CUTS=[(75,215),(216,397),(398,538),(593,763),(764,931),(932,1055)]
def stage(n):return next(k for k in STAGES if k[2]<=n<=k[3])
def heading(g,w,n,title):
    text(g,16,28,'ROBODOJO    /    13    ·    #130',MINT,21)
    text(g,w/2,28,title,INK,23,'mm')
    text(g,w-16,28,f'Frame  {n:04} / 1074    ·    {n/30:05.2f} s',MUTED,19,'rm')
    g.line((16,54,w-16,54),fill=LINE,width=2)
def legend(g,w,h,n,info):
    g.line((16,h-35,w-16,h-35),fill=LINE,width=3)
    g.line((16,h-35,16+(w-32)*n/1074,h-35),fill=MINT,width=3)
    text(g,16,h-17,info,MUTED,16)
    text(g,w-16,h-17,'SE3 Labs   ·   CC BY 4.0     /     I2RT YAM    ·    MIT     /     Isaac Sim    ·    PhysX 240 Hz',MUTED,15,'rm')
def status(track,n,i):
    if track['dual'][n,i]:return 'Grasped'
    if track['covered'][n,i]:return 'Covered'
    if track['rim'][n,i]>1:return 'Lifted'
    return 'Exposed'
def make_compare(f,dst):
    frames=dst/'frames';frames.mkdir(exist_ok=True)
    maps=dict(np.load(J/'rays.npz'));t=dict(np.load(f/'track.npz'))
    w,h=608,342;width,height=1876,936
    with ExitStack() as stack:
        read=lambda name,w=w,h=h:stack.enter_context(reader(name,w,h))
        real=read(D/'topdown.mp4');wl=read(D/'wrist_left.mp4');wr=read(D/'wrist_right.mp4')
        top=read(f/'top.mp4');wide=read(f/'wide.mp4');hand=read(f/'wrist.mp4',1280,720);profile=read(f/'profile.mp4')
        emit=stack.enter_context(writer(dst/'compare.mp4',width,height))
        for n in range(1075):
            im=Image.new('RGB',(width,height),BG);g=ImageDraw.Draw(im)
            key,s,a,b,i=stage(n);j=active(n);side=['Left wrist','Right wrist'][j]
            heading(g,width,n,'Cover and reveal in order     /     '+s)
            m=maps[['wrist_left','wrist_right'][j]]
            sim=Image.fromarray(np.asarray(hand())[m[:,:,1],m[:,:,0]]).resize((w,h),Image.Resampling.BILINEAR)
            pics=[real(),top(),wide(),[wl(),wr()][j],sim,profile()]
            for k,(title,pic) in enumerate(zip(['Real    /    Overhead','Sim    /    Calibrated overhead','Sim    /    Both arms','Real    /    '+side,'Sim    /    '+side,'Sim    /    Rear detail, mirrored sides'],pics)):
                x,y=14+(k%3)*620,94+(k//3)*379
                label(g,x,y-20,title,[GOLD,MINT,BLUE][k%3]);im.paste(pic,(x,y))
            for k in range(3):
                x=14+k*620
                g.rounded_rectangle((x,828,x+608,884),8,fill='#15313f',outline=COLS[k] if k==i else LINE,width=2)
                text(g,x+18,855,SHORT[k],COLS[k],22)
                text(g,x+168,855,status(t,n,k),INK,20)
                text(g,x+584,855,f'Rim height    {abs(t["rim"][n,k]) if abs(t["rim"][n,k])<.05 else t["rim"][n,k]:.1f} mm',MUTED,18,'rm')
            legend(g,width,height,n,'Corrected physics below · Active wrist view · Cup poses unknown during occlusion')
            if n in [0,106,125,170,215,296,368,452,499,578,672,716,847,896,1000,1044,1074]:im.save(frames/f'compare_{n:04}.jpg',quality=94)
            emit(im)
    print('COMPARE OK',dst/'compare.mp4',flush=True)
def variants(root):
    Wd,Ht=1536,996;w,h=744,418
    src=['direct','measured','preload','final'];names=['Leader commands','Measured joints','Preload only','Preload + wrist']
    tr=[dict(np.load(root/k/'track.npz'))for k in src]
    drifts=[np.linalg.norm(a[:,3:6,:3]-a[:1,3:6,:3],axis=-1).max(1)*1000 for a in [np.load(root/k/'states.npz')['pose']for k in src]]
    with ExitStack() as st:
        read=[st.enter_context(reader(root/x/'profile.mp4',w,h))for x in src]
        emit=st.enter_context(writer(root/'control.mp4',Wd,Ht))
        for n in range(1075):
            im=Image.new('RGB',(Wd,Ht),BG);g=ImageDraw.Draw(im)
            heading(g,Wd,n,'Four controls, one initial state    /    '+stage(n)[1])
            for j,v in enumerate(read):
                x=16+j%2*760;y=91+j//2*456
                label(g,x,y-18,names[j],MINT if j==3 else GOLD)
                text(g,x+w,y-18,f'Covered {tr[j]["covered"][n].sum()} / 3    ·    Peak drift {drifts[j][n]:.1f} mm',INK,17,'rm')
                im.paste(v(),(x,y))
            legend(g,Wd,Ht,n,'Rear view · Green left, dark blue right · Same initial state')
            if n in [125,578,1074]:im.save(root/'frames'/f'control_{n:04}.jpg',quality=94)
            emit(im)
    print('CONTROL OK',flush=True)
def detail(root):
    w,h=592,333;ww,hh=1840,752
    tracks=[dict(np.load(root/x/'track.npz'))for x in ('final','open')]
    with ExitStack() as st:
        clips=[st.enter_context(reader(x,w,h))for x in [D/'wrist_right.mp4',root/'final/profile.mp4',root/'open/profile.mp4']]
        emit=st.enter_context(writer(root/'detail.mp4',ww,hh))
        for n in range(1075):
            photos=[v() for v in clips]
            if n<930:continue
            im=Image.new('RGB',(ww,hh),BG);g=ImageDraw.Draw(im)
            heading(g,ww,n,'Last reveal    /    Only right grip changes')
            for i,title in enumerate(['Real   /   Right wrist','Corrected   /   Normal grip','Control   /   Stay open']):
                x=16+i*608;label(g,x,74,title,[GOLD,MINT,BLUE][i]);im.paste(photos[i],(x,96))
                if i:text(g,x+w,74,f'Gap {tracks[i-1]["gap"][n,1]:.1f} mm',INK,18,'rm')
            text(g,20,465,'Rim height over the green block   /   mm',MUTED,20)
            for i,k in enumerate(['Corrected','Stay open']):
                text(g,1090+i*353,465,k+f'   {tracks[i]["rim"][n,2]:.1f} mm',[MINT,BLUE][i],20)
            def pt(n,v):return 65+1746*(n-930)/144,657-v*1.5
            for height in [0,50,100]:
                g.line((*pt(930,height),*pt(1074,height)),fill=LINE)
                text(g,45,pt(930,height)[1],str(height),MUTED,15,'rm')
            for i,k in enumerate(tracks):
                g.line([pt(t,k['rim'][t,2]) for t in range(930,1075)],fill=[MINT,BLUE][i],width=3)
            for t in [930,958,980,1000,1020,1044,1074]:
                text(g,pt(t,0)[0],681,str(t),MUTED,16,'mm')
            g.line((*pt(958,-4),*pt(958,103)),fill=GOLD,width=2)
            text(g,pt(958,0)[0]+12,524,'Split after F958',GOLD,17)
            g.line((*pt(n,-4),*pt(n,103)),fill=INK,width=2)
            legend(g,ww,hh,n,'Identical through F958. On the right, only green stays covered.')
            if n==1000:im.save(root/'frames/detail_1000.jpg',quality=94)
            emit(im)
    print('DETAIL OK',flush=True)
if __name__=='__main__':
    f=Path(sys.argv[1]).resolve()
    dest=D if f==D/'final' else f
    if len(sys.argv)<3 or sys.argv[2]=='compare':make_compare(f,dest)
    if f.name=='final' and (f.parent/'open/profile.mp4').is_file():
        if len(sys.argv)<3 or sys.argv[2]=='variants':
            (f.parent/'frames').mkdir(exist_ok=True)
            variants(f.parent);detail(f.parent)
            from review13 import page
            page(f.parent)
