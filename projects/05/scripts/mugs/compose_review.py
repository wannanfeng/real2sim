"""Physical comparison video from the two independently solved state histories. All displayed images are native frames."""
from compose import *
from chart import traces,panel,chart,OLD,GRAIN
from compare_review import P,summary,observations
from scipy.signal import find_peaks
from functools import lru_cache
COLS=[16,656,1296];W=608
def head(im,n,title):
    g=ImageDraw.Draw(im)
    text(g,16,30,'05  /  #99  ·  Hang Mugs',MINT,25)
    text(g,960,30,title,INK,26,'mm')
    text(g,1904,30,f'Frame  {n:03d}    ·    {n/30:.2f} s    /    1×',MUTED,22,'rm')
    g.line((16,56,1904,56),fill=LINE,width=2)
    return g
def footer(g,n,a,b):
    g.line((16,1033,1904,1033),fill=LINE,width=4)
    g.line((16,1033,16+1888*(n-a)/(b-a),1033),fill=MINT,width=4)
    text(g,16,1057,'Real  SE3 Labs  ·  CC BY 4.0     /     I2RT YAM  ·  MIT     /     Original rate  30 fps',MUTED,17)
    text(g,1904,1057,'Corrected actions  ·  PhysX 480 Hz    /    Free object dynamics',MUTED,17,'rm')
def precompute(f):
    z=np.load(f/'states.npz');r=np.load(f/'pairs.npz');g=np.loadtxt(f/'gap.csv',delimiter=',',skiprows=1)
    m=matrices(z['pose'][:984,0])
    return dict(angle=np.degrees(np.arctan2(m[:,1,0],m[:,0,0]))%360,height=r['height_mm'][::16],peg=r['peg'][::16],held=r['held'][::16],hang=r['hung'][::16],gap=g[:984])
def title(n):
    return next(t for s,t in reversed(CUES)if n>=s)
def arms(f):
    k0,k1=map(precompute,[P,f])
    with ExitStack()as stack:
        readers=[stack.enter_context(reader(x,W,342))for x in [D/'topdown.mp4',P/'top.mp4',f/'top.mp4',P/'wide.mp4',f/'wide.mp4',D/'wrist_left.mp4',D/'wrist_right.mp4']]
        send=stack.enter_context(writer(f/'arms.mp4',1920,1080))
        for n in range(984):
            im=Image.new('RGB',(1920,1080),BG)
            g=head(im,n,title(n))
            frames=[get()for get in readers];j=0 if 303<=n<614 else 1
            for i,(u,t,c) in enumerate(zip(COLS,['Real   /   Overhead','Initial   /   Calibrated view','Revised   /   Calibrated view'],[GOLD,OLD,MINT])):
                label(g,u,76,t,c);im.paste(frames[i],(u,95))
                label(g,u,456,[f'Real   /   {"Left"if not j else "Right"} wrist','Initial   /   Both arms','Revised   /   Both arms'][i],c)
                im.paste(frames[5+j if i==0 else i+2],(u,475))
                g.rounded_rectangle((u,833,u+W,1015),radius=12,fill='#102938')
            text(g,36,866,'Target',GOLD,23)
            text(g,36,905,'White on peg 1, pink on peg 5',INK,22)
            text(g,36,950,'Synchronized swings and impacts after release',MUTED,19)
            text(g,36,983,'Peg numbers follow tip height from low to high.',MUTED,19)
            for i,k in enumerate([k0,k1]):
                x=COLS[i+1]+20
                text(g,x,865,f'Stand yaw    {k["angle"][n]:.1f}°',OLD if i==0 else MINT,22)
                text(g,x+568,865,f'Gap    L {k["gap"][n,3]:.1f}   R {k["gap"][n,4]:.1f} mm',MUTED,18,'rm')
                for h,lab in enumerate(['White','Pink'],1):
                    y=884+h*44
                    status='Grasped' if k['held'][n,h]else f'On peg {k["peg"][n,h]}' if k['hang'][n,h]else 'Threaded' if k['peg'][n,h] else 'Free'
                    text(g,x,y,lab,INK,22);text(g,x+110,y,status,INK,21)
                    text(g,x+568,y,f'Low point    {k["height"][n,h]:.1f} mm',MUTED,20,'rm')
            footer(g,n,0,983);send(im)
            if n in [180,539,600,665,910,983]:im.save(f/f'frames/arms_{n:04d}.jpg',quality=94)
def inset(im,rect,size):
    return im.crop(rect).resize(size,Image.Resampling.BICUBIC)
def close(f):
    a,b=traces(f)
    with ExitStack()as stack:
        inputs=[(D/'topdown.mp4',640,360),(P/'top.mp4',960,540),(f/'top.mp4',960,540),
                (D/'wrist_right.mp4',640,360),(D/'wrist_left.mp4',640,360),(P/'wide.mp4',1280,720),(f/'wide.mp4',1280,720)]
        reads=[stack.enter_context(reader(*spec))for spec in inputs]
        send=stack.enter_context(writer(f/'close.mp4',1920,1080))
        for n in range(760):
            if n<500:
                for r in reads:r()
                continue
            frames=[r()for r in reads]
            im=Image.new('RGB',(1920,1080),BG)
            g=head(im,n,'Stand rotation under load' if n<574 else 'White mug release and swing')
            for i,(u,t,c)in enumerate(zip(COLS,['Real   /   Overhead crop','Initial   /   Overhead crop','Revised   /   Overhead crop'],[GOLD,OLD,MINT])):
                label(g,u,77,t,c)
                crop=(228,153,380,253) if i==0 else (342,230,570,380)
                im.paste(inset(frames[i],crop,(608,400)),(u,96))
                if i==0:
                    left=n>=630
                    title='Left wrist   /   Rim projection' if left else 'Right wrist   /   Knot and base edge'
                    roi=(366,0,640,146)if left else (148,64,452,226)
                    tile=inset(frames[4 if left else 3],roi,(608,324))
                else:
                    title='Stand detail from wide view'
                    tile=inset(frames[4+i],(400,276,780,478),(608,324))
                label(g,u,515,title,c);im.paste(tile,(u,533))
            panel(im,(16,866,904,161),n,a,'Stand turn since contact · °',500,615,-22,5,[-20,-10,0],18)
            panel(im,(969,866,930,161),n,b,'Mug base · px',580,759,-18,16,[-15,0,15],18)
            # Keep the chart guides apart from the trace legend.
            g.rectangle((1305,857,1890,894),fill=BG)
            for j,(t,c) in enumerate([('Real',GOLD),('Initial',OLD),('Revised',MINT),('Knot',GRAIN)]):
                text(g,1440+110*j,877,'● '+t,c,17)
            footer(g,n,500,759);send(im)
            if n in [529,539,574,585,599,613,640,668,700,759]:im.save(f/f'frames/close_{n:04d}.jpg',quality=95)
        for _ in range(760,984):
            for r in reads:r()
if __name__=='__main__':
    f=Path(sys.argv[1]);(f/'frames').mkdir(exist_ok=True)
    chart(f);close(f);print('Close-up',f/'close.mp4',flush=True)
    arms(f);print('Both arms',f/'arms.mp4',flush=True)
