"""Frame-locked observations and unfiltered contact-driven renders. No motion generation."""
from common import *
import sys,subprocess,shutil,os
from PIL import Image, ImageDraw, ImageFont
from contextlib import ExitStack,contextmanager
BG='#091a27';LINE='#2d4655';INK='#f0f7f6';MUTED='#a1b8c7';MINT='#63e2be';GOLD='#f7c37a';BLUE='#91bfff';RED='#f39687'
@lru_cache(None)
def font(z):
    if os.environ.get('STACK_FONT'):return ImageFont.truetype(os.environ['STACK_FONT'],z)
    src=Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')
    if not src.exists():raise FileNotFoundError('Install fonts-dejavu-core or set STACK_FONT to a TrueType font.')
    return ImageFont.truetype(str(src),z)
def text(g,x,y,s,col=INK,size=18,an='lm'):g.text((x,y),s,fill=col,font=font(size),anchor=an)
def label(g,x,y,s,c):
    g.rounded_rectangle([x,y-8,x+5,y+8],radius=2,fill=c);text(g,x+14,y,s,c,19)
@contextmanager
def reader(f,width,height):
    # ffmpeg does the resampling once, preserving frame order.
    with subprocess.Popen(['ffmpeg','-loglevel','error','-threads','1','-filter_threads','1','-i',str(f),'-vf',f'scale={width}:{height}:flags=bicubic','-f','rawvideo','-pix_fmt','rgb24','-threads','1','-'],stdout=subprocess.PIPE)as p:
        def get():
            data=p.stdout.read(width*height*3)
            if len(data)!=width*height*3:raise RuntimeError(f'Unexpected EOF: {f}')
            return Image.frombytes('RGB',(width,height),data)
        try:yield get
        finally:p.stdout.close()
@contextmanager
def writer(f,w,h):
    tmp=f.with_suffix('.part.mp4')
    with subprocess.Popen(['ffmpeg','-v','error','-y','-threads','2','-f','rawvideo','-pix_fmt','rgb24','-s',f'{w}x{h}','-r','30','-i','-','-c:v','libx264','-threads','2','-g','15','-crf','18','-preset','veryfast','-movflags','+faststart','-pix_fmt','yuv420p',str(tmp)],stdin=subprocess.PIPE) as p:
        yield lambda im:p.stdin.write(im.tobytes())
        p.stdin.close()
        if p.wait():raise RuntimeError('encoding failed')
    tmp.replace(f)
from evaluate import STAGES
LABELS=['Both arms approach','Right hand holds base','Base moves forward, purple end on table','Right hand lifts green','Left drags and turns orange','Left regrasp, both arms holding','Right seats green','Left seats orange','Right nudges and picks up red','Red aligns, base shifts','Left hand lifts blue','Left seats blue','Both arms withdraw']
STAMPS=[0,181,225,304,361,390,478,526,575,605,718,750,780,925,940,1066,1106,1256,1340,1378,1404,1425,1511,1658,1686,1740]
def phase(n):return next(i for i,(_,a,b,_) in enumerate(STAGES) if a<=n<=b)
def base(w,h,idx,names,coords,near=False):
    img=Image.new('RGB',(w,h),BG);g=ImageDraw.Draw(img)
    text(g,20,29,'ROBODOJO   /   34    ·    #390',MINT,21)
    text(g,w//2,29,'Stacking toy    /    '+LABELS[idx],INK,24,'mm')
    g.line((20,58,w-20,58),fill=LINE,width=1)
    for i,(name,(x,y)) in enumerate(zip(names,coords)):
        label(g,x,y-18,name,GOLD if name.startswith('Real') else MINT)
    text(g,18,h-18,'In sync  ·  30 Hz     /     SE3 Labs  ·  CC BY 4.0     /     I2RT YAM  ·  MIT     /     Isaac Sim  ·  PhysX 240 Hz',MUTED,16)
    text(g,w-18,h-18,'Corrected controls · Free contact · Wrist calibration error' if near else 'Corrected controls · No extra return motion',MUTED,16,'rm')
    g.line((18,h-37,w-18,h-37),fill=LINE,width=3)
    return img
def footer(img,n,flags,metric):
    w,h=img.size;g=ImageDraw.Draw(img)
    text(g,w-20,29,f'Frame  {n:04d} / 1740     ·     {n/30:05.2f} s',MUTED,20,'rm')
    text(g,20,h-65,'Seated',MUTED,19)
    for i,(name,c) in enumerate(zip(['G','O','R','B'],['#b8db66','#ffb45d','#ff7b74','#7ec8f7'])):
        x=126+i*68
        g.rounded_rectangle((x,h-81,x+58,h-49),radius=6,fill=c if flags[i] else LINE)
        text(g,x+29,h-65,name,BG if flags[i] else MUTED,19,'mm')
    text(g,412,h-65,f'{sum(flags)} / 4',INK,21)
    text(g,w-20,h-65,metric,INK,19,'rm')
    g.line((18,h-37,18+(w-36)*n/1740,h-37),fill=MINT,width=3)
def compose(f,near):
    key='close' if near else 'compare';dest=f/(key+'.mp4')
    imgs=f/'frames';imgs.mkdir(exist_ok=True)
    flags=[];obs=np.load(f/'robot.npz');gap=obs['gap_mm'];log=obs['measured_gap_mm']
    fits=np.load(f/'fits.npz')
    for c in ['green','orange','red','blue']:flags.append(fits[c+'__seated'][::8])
    flags=np.stack(flags,1)
    names=['Real   /   Overhead','Sim   /   Calibrated overhead','Sim   /   Both arms','Real   /   Left wrist','Sim   /   Detail','Real   /   Right wrist']
    side=['Left','Right']
    if near:w,h=768,432;cols=2
    else:w,h=576,324;cols=3
    positions=[(18+(w+12)*(i%cols),97+(h+40)*(i//cols))for i in range(2*cols)]
    width=36+cols*w+12*(cols-1);height=97+2*h+40+96+1
    bg={};annot=['Base','Red','Orange','Green','Blue']
    with ExitStack()as stack:
        def read(path):return stack.enter_context(reader(path,w,h))
        if near:
            stream=[read(f/'side.mp4'),read(f/'high.mp4'),read(W/'wrist_left.mp4'),read(W/'wrist_right.mp4'),read(f/'wl.mp4'),read(f/'wr.mp4')]
        else:stream=[read(W/'topdown.mp4'),read(f/'top.mp4'),read(f/'wide.mp4'),read(W/'wrist_left.mp4'),read(f/'side.mp4'),read(W/'wrist_right.mp4')]
        emit=stack.enter_context(writer(dest,width,height))
        for n in range(1741):
            idx=phase(n);j=0 if idx in (4,5,7,10,11,12)else 1
            if near:names=['Sim   /   Side view by stage','Sim   /   High rear view (left and right reversed)','Real   /   '+side[j]+' wrist','Sim   /   '+side[j]+' wrist (vendor calibration)']
            if idx not in bg:bg[idx]=base(width,height,idx,names,positions,near)
            img=bg[idx].copy();views=[s() for s in stream]
            if near:views=views[:2]+[views[2+j],views[4+j]]
            for loc,view in zip(positions,views):img.paste(view,loc)
            msg=f'Gap   L  {gap[n,0]:4.1f}  /  R  {gap[n,1]:4.1f}  mm      ·      Measured   L  {log[n,0]:4.1f}  /  R  {log[n,1]:4.1f}  mm'
            if near:
                if idx in (6,7,9,11,12):
                    c,k={6:('green','Green'),7:('orange','Orange'),9:('red','Red'),11:('blue','Blue'),12:('blue','Blue')}[idx]
                    d=fits[c+'__peg_axis_depth_mm'][n*8];tilt=fits[c+'__relative_tilt_deg'][n*8];off=fits[c+'__center_error_mm'][n*8];inside=fits[c+'__inserted'][n*8]
                    msg=f'{k}      Hole offset  {off:5.1f} mm      Tilt in base frame  {tilt:4.1f}°      '+(f'Depth  {d:4.1f} mm' if inside else 'Insertion unconfirmed')
                elif idx<3:msg='Red end rises. Purple end stays too low for a full lift.'
                else:msg=f'{side[j]} gap      Measured  {log[n,j]:4.1f}  /  Sim  {gap[n,j]:4.1f} mm'
            footer(img,n,flags[n],msg)
            if n in STAMPS:img.save(imgs/f'{key}_{n:04d}.jpg',quality=95)
            emit(img)
            if n%300==0:print(key,n,flush=True)
    print('ENCODED',dest,flush=True)
if __name__=='__main__':
    for key in (sys.argv[2:] or ['compare','close']):compose(Path(sys.argv[1]),key=='close')
