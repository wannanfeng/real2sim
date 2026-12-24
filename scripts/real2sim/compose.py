"""Frame-locked observations and unfiltered contact-driven renders. No motion generation."""
from common import *
import sys,subprocess,shutil
from PIL import Image, ImageDraw, ImageFont
from contextlib import ExitStack,contextmanager
BG='#091a27';LINE='#2d4655';INK='#f0f7f6';MUTED='#a1b8c7';MINT='#63e2be';GOLD='#f7c37a';BLUE='#91bfff';RED='#f39687'
COLORS=['#a5df87','#36dbd4','#7cbcff'];BTN=['Left','Middle','Confirm']
def active(n):
    return (1,1) if n<159 else (2,1) if n<207 else (0,0) if n<252 else (2,1)
@lru_cache(None)
def font(z):
    if os.environ.get('PRESS_FONT'):return ImageFont.truetype(os.environ['PRESS_FONT'],z)
    src=Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')
    if not src.exists():raise FileNotFoundError('Install fonts-dejavu-core or set PRESS_FONT to a TrueType font.')
    return ImageFont.truetype(str(src),z)
def text(g,x,y,s,col=INK,size=18,an='lm'):g.text((x,y),s,fill=col,font=font(size),anchor=an)
def label(g,x,y,s,c):
    g.rounded_rectangle([x,y-8,x+5,y+8],radius=2,fill=c);text(g,x+14,y,s,c,19)
@contextmanager
def reader(f,width,height):
    # ffmpeg does the resampling once, preserving frame order.
    with subprocess.Popen(['ffmpeg','-loglevel','error','-threads','2','-i',str(f),'-vf',f'scale={width}:{height}:flags=bicubic','-f','rawvideo','-pix_fmt','rgb24','-threads','1','-'],stdout=subprocess.PIPE)as p:
        def get():
            data=p.stdout.read(width*height*3)
            if len(data)!=width*height*3:raise RuntimeError(f'Unexpected EOF: {f}')
            return Image.frombytes('RGB',(width,height),data)
        try:yield get
        finally:p.stdout.close()
@contextmanager
def writer(f,w,h):
    tmp=f.with_suffix('.part.mp4')
    with subprocess.Popen(['ffmpeg','-v','error','-y','-threads','2','-f','rawvideo','-pix_fmt','rgb24','-s',f'{w}x{h}','-r','30','-i','-','-c:v','libx264','-threads','4','-g','15','-crf','15','-preset','veryfast','-movflags','+faststart','-pix_fmt','yuv420p',str(tmp)],stdin=subprocess.PIPE) as p:
        yield lambda im:p.stdin.write(im.tobytes())
        p.stdin.close()
        if p.wait():raise RuntimeError('encoding failed')
    tmp.replace(f)
def traces(f):
    st=np.load(f/'substeps.npz')['stroke']
    ev=load(f/'switches.json')['events']
    return st,ev
def progress(g,seq,n,x,y):
    for i,j in enumerate([1,1,2,0,2]):
        done=seq[i][0]<=n*8 if i<len(seq) else False
        mark=BTN[seq[i][1]] if done else BTN[j]
        c=COLORS[seq[i][1]] if done else LINE
        g.rounded_rectangle((x+i*96,y-19,x+i*96+90,y+19),radius=7,fill=c)
        text(g,x+i*96+45,y,str(i+1)+'  '+mark,BG if done else MUTED,15,'mm')
def gauge(g,x,y,w,col,value):
    g.rounded_rectangle([x,y-5,x+w,y+5],radius=4,fill=LINE)
    if value>0.04:g.rounded_rectangle([x,y-5,x+min(1,max(0,value)/6)*w,y+5],radius=4,fill=col)
    t=x+w*2.7/6;g.line((t,y-10,t,y+10),fill=INK,width=2)
def header(g,w,n,title):
    text(g,16,30,'ROBODOJO     /     17    ·    #170',MINT,22)
    text(g,w/2,30,title,INK,24,'mm')
    text(g,w-16,30,f'Frame  {n:03} / 309     ·     {n/30:.2f} s',MUTED,19,'rm')
    g.line((16,58,w-16,58),fill=LINE)
def footer(g,w,h,n,txt):
    g.line((16,h-35,w-16,h-35),fill=LINE,width=3)
    g.line((16,h-35,16+(w-32)*n/309,h-35),fill=MINT,width=3)
    text(g,16,h-16,txt,MUTED,16)
    text(g,w-16,h-16,'SE3 Labs  ·  CC BY 4.0    /    I2RT YAM  ·  MIT    /    Isaac Sim  ·  PhysX 240 Hz',MUTED,15,'rm')
def make_compare(f,dst):
    dst.mkdir(exist_ok=True,parents=True)
    frames=dst/'frames';frames.mkdir(exist_ok=True)
    st,ev=traces(f);maps=dict(np.load(J/'rays.npz'))
    w,h=608,342;width,height=1876,924
    with ExitStack() as stack:
        read=lambda name,w=w,h=h:stack.enter_context(reader(name,w,h))
        top=read(D/'topdown.mp4');wl=read(D/'wrist_left.mp4');wr=read(D/'wrist_right.mp4')
        wide=read(f/'wide.mp4');reg=read(f/'top.mp4');profile=read(f/'profile.mp4');hand=read(f/'wrist.mp4',1280,720)
        emit=stack.enter_context(writer(dst/'compare.mp4',width,height))
        for n in range(310):
            img=Image.new('RGB',(width,height),BG);g=ImageDraw.Draw(img)
            key,j=active(n);side=['Left wrist','Right wrist'][j]
            header(g,width,n,'Press by number    /    Middle × 2 → Confirm → Left × 1 → Confirm')
            a=maps[['wrist_left','wrist_right'][j]]
            cam=Image.fromarray(np.asarray(hand())[a[:,:,1],a[:,:,0]]).resize((w,h),Image.Resampling.BILINEAR)
            views=[top(),reg(),wide(),[wl(),wr()][j],cam,profile()]
            for i,(s,photo) in enumerate(zip(['Real   /   Overhead','Sim   /   Calibrated overhead','Sim   /   Both arms','Real   /   '+side,'Sim   /   '+side,'Sim   /   '+BTN[key]+' side'],views)):
                x,y=14+(i%3)*620,97+(i//3)*379
                label(g,x,y-19,s,[GOLD,MINT,BLUE][i%3]);img.paste(photo,(x,y))
            progress(g,ev,n,16,854)
            for i,col in enumerate(COLORS):
                x=521+i*448;value=st[n*8,i]
                text(g,x,854,BTN[i],col,19);gauge(g,x+90,854,215,col,value)
                text(g,x+419,854,f'{value:.2f} mm',INK,19,'rm')
            footer(g,width,height,n,'Bars show travel. White line at 2.7 mm. Bottom left shows trigger order.')
            if n in [0,108,140,189,232,278,309]:img.save(frames/f'compare_{n:03d}.jpg',quality=96)
            emit(img)
        # Consume the separate home extension in the full view before closing its decoder.
        for _ in range(len(st[::8])-310):wide()
    print('COMPARE OK',dst/'compare.mp4',flush=True)

def chart(g,x,y,w,h,tr,ev,n):
    g.rounded_rectangle((x,y,x+w,y+h),radius=8,fill='#102735')
    for i in range(3):
        yy=y+66+i*84
        text(g,x+13,yy-21,BTN[i],COLORS[i],17)
        def pt(f,z):return (x+96+(w-116)*f/309,yy-8.3*z)
        g.line((*pt(0,0),*pt(309,0)),fill=LINE,width=1)
        for k in range(0,307,5):g.line((*pt(k,2.7),*pt(k+2,2.7)),fill='#688294')
        g.line([pt(k/8,v) for k,v in enumerate(tr[:2473,i])],fill=COLORS[i],width=3)
        X,Y=pt(n,tr[n*8,i]);g.ellipse([X-4,Y-4,X+4,Y+4],fill=INK)
    g.line((X,y+10,X,y+242),fill=INK,width=1)
    for f in range(0,309,60):text(g,pt(f,0)[0],y+260,f'{f/30:.0f} s',MUTED,16,'mm')
    s=' → '.join(BTN[j] for t,j in ev if t<=n*8) or 'Waiting for press'
    text(g,x+14,y+300,s,INK,21)
def variants(kind):
    detail=kind=='detail'
    tags=['final','skip'] if detail else ['direct','measured','final','stiff']
    titles=['Corrected','Raise right wrist for press 2'] if detail else ['Raw commands','Measured joints','Corrected','Same inputs, 3× stiffness']
    data=[traces(D/k)for k in tags];width,height=1480,978
    with ExitStack() as stack:
        clips=[stack.enter_context(reader(D/k/'profile.mp4',716,403))for k in tags]
        emit=stack.enter_context(writer(D/(kind+'.mp4'),width,height))
        for n in range(310):
            img=Image.new('RGB',(width,height),BG);g=ImageDraw.Draw(img)
            header(g,width,n,'Does the second middle press disappear?' if detail else 'Contact comparison    /    '+BTN[active(n)[0]])
            for j,read in enumerate(clips):
                x=16+732*(j%2);y=96+443*(j//2)
                st,seq=data[j];key=active(n)[0];i=sum(t<=8*n for t,_ in seq)
                label(g,x,y-20,titles[j],MINT if tags[j]=='final' else GOLD)
                text(g,x+716,y-20,f'{BTN[key]}  {st[n*8,key]:.2f} mm·{i} hits',INK,18,'rm')
                img.paste(read(),(x,y))
                if detail:
                    text(g,x,536,'Travel   /   mm',MUTED,17)
                    chart(g,x,566,716,334,st,seq,n)
            footer(g,width,height,n,'Same start. Only right-arm commands 117–159 change.' if detail else 'Same camera. Bottom right changes only button stiffness.')
            if n in [108,140,189,232,278,309]:img.save(D/'frames'/f'{kind}_{n:03d}.jpg',quality=94)
            emit(img)
    print(kind,'OK',flush=True)
if __name__=='__main__':
    if len(sys.argv)>1:
        f=Path(sys.argv[1]);make_compare(f,f)
    else:
        make_compare(D/'final',D)
        variants('control');variants('detail')
