"""Frame-locked observations and unfiltered contact-driven renders. No motion generation."""
from common import *
import sys,subprocess,shutil
from PIL import Image, ImageDraw, ImageFont
from contextlib import ExitStack,contextmanager
BG='#091a27';LINE='#2d4655';INK='#f0f7f6';MUTED='#a1b8c7';MINT='#63e2be';GOLD='#f7c37a';BLUE='#91bfff';RED='#f39687'
@lru_cache(None)
def font(z):
    if os.environ.get('MUGS_FONT'):return ImageFont.truetype(os.environ['MUGS_FONT'],z)
    src=Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')
    if not src.exists():raise FileNotFoundError('Install fonts-dejavu-core or set MUGS_FONT to a TrueType font.')
    return ImageFont.truetype(str(src),z)
def text(g,x,y,s,col=INK,size=18,an='lm'):g.text((x,y),s,fill=col,font=font(size),anchor=an)
def label(g,x,y,s,c):
    g.rounded_rectangle([x,y-8,x+5,y+8],radius=2,fill=c);text(g,x+14,y,s,c,19)
@contextmanager
def reader(f,width,height):
    # ffmpeg does the resampling once, preserving frame order.
    with subprocess.Popen(['ffmpeg','-loglevel','error','-filter_threads','1','-threads','1','-i',str(f),'-vf',f'scale={width}:{height}:flags=bicubic','-f','rawvideo','-pix_fmt','rgb24','-threads','1','-'],stdout=subprocess.PIPE)as p:
        def get():
            data=p.stdout.read(width*height*3)
            if len(data)!=width*height*3:raise RuntimeError(f'Unexpected EOF: {f}')
            return Image.frombytes('RGB',(width,height),data)
        try:yield get
        finally:p.stdout.close()
@contextmanager
def writer(f,w,h):
    tmp=f.with_suffix('.part.mp4')
    with subprocess.Popen(['ffmpeg','-v','error','-filter_threads','1','-y','-threads','1','-f','rawvideo','-pix_fmt','rgb24','-s',f'{w}x{h}','-r','30','-i','-','-c:v','libx264','-threads','2','-g','30','-crf','17','-preset','veryfast','-movflags','+faststart','-pix_fmt','yuv420p',str(tmp)],stdin=subprocess.PIPE) as p:
        yield lambda im:p.stdin.write(im.tobytes())
        p.stdin.close()
        if p.wait():raise RuntimeError('encoding failed')
    tmp.replace(f)
CUES=[(0,'Approach the stand'),(110,'Grasp stand top with right hand'),(146,'Lift and carry to table center'),(227,'Set down stand · Left arm approaches'),(391,'Grasp white mug rim with left hand'),(441,'Lift white mug · Find peg'),(530,'Guide white handle over peg 1'),(574,'Release · White mug swings'),(651,'Grasp pink mug rim with right hand'),(745,'Lift and raise pink mug'),(844,'Guide pink handle over peg 5'),(913,'Release · Both arms withdraw')]
def page(n,detail):
    im=Image.new('RGB',(1648,1080),BG);g=ImageDraw.Draw(im)
    k,t=next((i,t)for i,(s,t)in reversed(list(enumerate(CUES)))if s<=n)
    text(g,16,29,'ROBODOJO    /    05    ·    #99',MINT,23)
    text(g,824,29,f'{k+1:02}    {t}',INK,26,'mm')
    text(g,1632,29,f'Frame  {n:03} / 983     ·     {n/30:05.2f} s    /    1×',MUTED,20,'rm')
    g.line((16,56,1632,56),fill=LINE,width=2)
    g.line((16,1030,1632,1030),fill=LINE,width=4)
    g.line((16,1030,16+1616*n/983,1030),fill=MINT,width=4)
    text(g,16,1055,'White on 1 · Pink on 5    /    Corrected replay · PhysX 480 Hz',INK,19)
    text(g,1632,1055,'SE3 Labs  ·  CC BY 4.0     /     I2RT YAM  ·  MIT     /     Isaac Sim 5',MUTED,17,'rm')
    return im,g
def compare(f):
    videos=[(D/'topdown.mp4',16,88,'Real   /   Overhead video',GOLD),(f/'top.mp4',832,88,'Sim   /   Calibrated view',MINT),
            (f/'wide.mp4',16,570,'Sim   /   Both arms',MINT),(f/'profile.mp4',832,570,'Sim   /   Fixed close-up by stage',MINT)]
    with ExitStack()as stack:
        src=[stack.enter_context(reader(file,800,450))for file,*_ in videos]
        send=stack.enter_context(writer(f/'compare.mp4',1648,1080))
        for n in range(984):
            im,g=page(n,False)
            for k,(_,x,y,title,col)in enumerate(videos):
                im.paste(src[k](),(x,y));label(g,x,y-15,title,col)
            send(im)
            if n in [125,180,440,548,650,886,983]:im.save(f/f'frames/compare_{n:04}.jpg',quality=96)
def detail(f):
    v=np.load(f/'pairs.npz')
    peg=v['peg'];held=v['held'];hung=v['hung'];ht=v['height_mm'];tilt=v['tilt_deg']
    pair=[v['cup1'],v['cup2']]
    gap=np.loadtxt(f/'gap.csv',skiprows=1,delimiter=',')
    with ExitStack()as stack:
        near=stack.enter_context(reader(f/'profile.mp4',1088,612))
        files=[D/'wrist_left.mp4',D/'wrist_right.mp4',f/'wrist.mp4']
        src=[stack.enter_context(reader(file,528,297))for file in files]
        send=stack.enter_context(writer(f/'detail.mp4',1648,1080))
        for n in range(984):
            im,g=page(n,True);i=n*16
            label(g,16,73,'Sim   /   Fixed close-up by stage',MINT);im.paste(near(),(16,90))
            active='Left' if 304<=n<615 else 'Right'
            for k,title in enumerate(['Real   /   Left wrist','Real   /   Right wrist',f'Sim   /   {active} wrist']):
                x=16+544*k;label(g,x,716,title,GOLD if k<2 else MINT);im.paste(src[k](),(x,730))
            x=1124
            label(g,x,73,'Substep log   /   End of frame',MINT)
            g.rounded_rectangle((x,90,1632,702),12,fill='#102938')
            for k,name in enumerate(['Stand','White','Pink']):
                y=119+k*123
                u='Both fingers loaded'if held[i,k]else 'Hanging freely' if hung[i,k]else 'Peg through handle'if peg[i,k] else 'Free'
                color=GOLD if held[i,k] else MINT if hung[i,k] else MUTED
                text(g,x+20,y,name,INK,24);text(g,1612,y,u,color,21,'rm')
                text(g,x+20,y+35,f'Low point   {ht[i,k]:5.1f} mm',MUTED,19)
                text(g,1612,y+35,f'Tilt   {tilt[i,k]:4.1f}°',MUTED,19,'rm')
                if k:
                    lbl=f'Peg {peg[i,k]} depth    {pair[k-1][i,2]:5.1f} mm' if peg[i,k] else 'Peg outside handle'
                else:lbl='Pegs numbered by tip height, low to high'
                text(g,x+20,y+69,lbl,MINT if peg[i,k] else MUTED,19)
                g.line((x+20,y+94,1612,y+94),LINE,width=1)
            text(g,x+20,495,'Finger gap  /  mm',INK,22);text(g,x+300,495,'Measured',GOLD,19,'mm');text(g,x+433,495,'Sim',MINT,19,'mm')
            for j,side in enumerate(['Left arm','Right arm']):
                y=538+j*38
                text(g,x+20,y,side,INK,20)
                text(g,x+300,y,f'{gap[n,1+j]:.1f}',INK,20,'mm')
                text(g,x+433,y,f'{gap[n,3+j]:.1f}',INK,20,'mm')
            g.line((x+20,610,1612,610),LINE,width=1)
            text(g,x+20,638,'Depth runs along the peg to the handle midplane.',MUTED,17)
            text(g,x+20,670,'Also verify release, support and continuous hanging.',MUTED,17)
            send(im)
            if n in [125,180,440,548,650,886,983]:im.save(f/f'frames/detail_{n:04}.jpg',quality=96)
if __name__=='__main__':
    f=Path(sys.argv[1]);(f/'frames').mkdir(exist_ok=True)
    compare(f);print('Compare',f/'compare.mp4',flush=True)
    detail(f);print('Detail',f/'detail.mp4',flush=True)
