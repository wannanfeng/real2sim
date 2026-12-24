"""A separate, explicitly labelled film for the post-record return to q0."""
from base13 import *
from compose import Image,ImageDraw,reader,writer,text,label,BG,LINE,INK,MUTED,MINT,GOLD
def compose(f):
    z=np.load(f/'states.npz');tcp=z['tcp'];q=z['q']
    d=np.linalg.norm(tcp[:,:,:3,3]-tcp[0,:,:3,3],axis=2)*1e3
    with reader(f/'wide.mp4',800,450) as left,reader(f/'profile.mp4',800,450) as right,writer(f/'return.mp4',1648,642) as emit:
        for i in range(1044,len(q)):
            im=Image.new('RGB',(1648,642),BG);g=ImageDraw.Draw(im)
            text(g,16,28,'ROBODOJO   /   13   ·   #130',MINT,22)
            text(g,824,28,'Return both arms to initial joints',INK,23,'mm')
            text(g,1632,28,f'Frame {i}' if i<=1074 else f'Sim extension    +{(i-1074)/30:.2f} s',GOLD,19,'rm')
            label(g,16,76,'Both arms',MINT);label(g,832,76,'Rear detail, mirrored sides',MINT)
            im.paste(left(),(16,96));im.paste(right(),(832,96))
            text(g,16,576,f'TCP distance from start      Left {d[i,0]:.1f} mm      Right {d[i,1]:.1f} mm',INK,20)
            text(g,1632,576,'Recording ends at F1074. Simulation adds 108 frames.',GOLD,18,'rm')
            g.line((16,603,1632,603),fill=LINE,width=3);g.line((16,603,16+1616*(i-1044)/138,603),fill=MINT,width=3)
            text(g,16,624,'Home uses initial follower joints. Official scoring was not run.',MUTED,15)
            text(g,1632,624,'SE3 Labs   ·   CC BY 4.0     /     I2RT YAM    ·    MIT     /     Isaac Sim    ·    PhysX 240 Hz',MUTED,15,'rm')
            if i==1182:im.save(f/'return.jpg',quality=95)
            emit(im)
if __name__=='__main__':compose(Path(sys.argv[1]))
