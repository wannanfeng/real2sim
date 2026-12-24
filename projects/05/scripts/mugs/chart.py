"""Frame-aligned review charts. Observations remain separate from physics."""
from common import *
from compose import BG,MUTED,LINE,GOLD,MINT,INK,text,label
from compare_review import observations,diag,P
from PIL import Image,ImageDraw
import sys
OLD='#8baaf6';GRAIN='#f1b9e2'
def traces(f):
    ref=observations();known=diag(P)[1];now=diag(f)[1]
    ur=ref[:,0]-np.nanmedian(ref[500:530,0])
    return [(ur,GOLD),(known[:,1],OLD),(now[:,1],MINT),(ref[:,1],GRAIN)],[(ref[:,2],GOLD),(known[:,2],OLD),(now[:,2],MINT)]
def panel(im,xy,n,values,name,a,b,lo,hi,marks,fontsize=20):
    x,y,w,h=xy;g=ImageDraw.Draw(im)
    text(g,x,y+11,name,INK,fontsize)
    left,right=x+46,x+w-18;top,bottom=y+39,y+h-34
    def pos(k):return left+(k-a)/(b-a)*(right-left)
    def level(u):return bottom-(u-lo)/(hi-lo)*(bottom-top)
    for u in marks:
        v=level(u);g.line((left,v,right,v),fill=LINE,width=2 if u==0 else 1)
        text(g,left-10,v,str(u),MUTED,fontsize-4,'rm')
    for k in np.linspace(a,b,6).astype(int):
        text(g,pos(k),bottom+16,str(k),MUTED,fontsize-4,'mm')
    for i,(signal,color) in enumerate(values):
        points=[(pos(k),level(signal[k]))for k in range(a,b+1)if np.isfinite(signal[k])]
        if len(points)<2:continue
        if i==3:
            for u,v in points[::2]:g.ellipse((u-2,v-2,u+2,v+2),fill=color)
        else:g.line(points,color,width=3,joint='curve')
    if n is not None and a<=n<=b:
        g.line((pos(n),top,pos(n),bottom),INK,width=2)
        for signal,color in values:
            if np.isfinite(signal[n]):
                u,v=pos(n),level(signal[n]);g.ellipse((u-5,v-5,u+5,v+5),fill=color)
def chart(f):
    a,b=traces(f)
    im=Image.new('RGB',(1580,1000),BG);g=ImageDraw.Draw(im)
    text(g,42,48,'Hang Mugs    /    Stand turn and mug swing',INK,30)
    for x,c,t in [(735,GOLD,'Overhead'),(925,GRAIN,'Wood knot'),(1130,OLD,'Initial'),(1330,MINT,'Revised')]:
        label(g,x,48,t,c)
    panel(im,(42,100,1496,365),None,a,'Stand yaw change from initial heading  ·  °',500,615,-22,4,[-20,-15,-10,-5,0],24)
    panel(im,(42,505,1496,365),None,b,'Vertical position of white mug base relative to rest  ·  px',580,760,-18,16,[-15,-10,-5,0,5,10,15],24)
    text(g,42,912,'Source frames on the x-axis. Peg slope and the right wrist wood knot provide independent angles relative to pre-contact.',MUTED,20)
    text(g,42,951,'The real bright spot and simulated base center each use the F710–759 median as zero. Pixel amplitudes are approximate.',MUTED,20)
    im.save(f/'review.png')
if __name__=='__main__':chart(Path(sys.argv[1]))
