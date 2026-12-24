"""Illustrate independently measured image landmarks using raw lossless regions."""
from common import *
from compose import BG,MINT,GOLD,LINE,MUTED,INK,text,label
from PIL import Image,ImageDraw
def main():
    r=np.load(D/'optical_rgb.npz')['wrist_right'];d=np.load(D/'optical.npz')
    c=d['center'];gr=d['grain'][0,:,0];ang=d['peg'][1,:,0]
    back=Image.new('RGB',(1592,794),BG)
    g=ImageDraw.Draw(back)
    text(g,24,33,'Right wrist check   /   The base and pegs rotate together',INK,28)
    for j,n in enumerate([532,539,575]):
        i=n-505;x0=20+524*j
        im=Image.fromarray(r[i]).resize((504,504),Image.Resampling.LANCZOS)
        back.paste(im,(x0,108))
        label(g,x0,81,f'Frame   {n:03d}',MINT)
        pt=c[i];rr=np.deg2rad(29.-gr[i])
        x=x0+(pt[0]-220)*504/170;y=(pt[1]-70)*504/170+108
        dx,dy=np.cos(rr)*46*504/170,np.sin(rr)*46*.97*504/170
        g.line((x,y,x+dx,y+dy),GOLD,width=3)
        g.ellipse((x+dx-20,y+dy-20,x+dx+20,y+dy+20),outline=GOLD,width=3)
        g.ellipse((x-4,y-4,x+4,y+4),fill=INK)
        text(g,x0,646,'Base knot',MUTED,22);text(g,x0+490,646,f'{gr[i]:+.1f}°',GOLD,23,'rm')
        text(g,x0,684,'Top peg from above',MUTED,22);text(g,x0+490,684,f'{ang[n-300]-np.median(ang[200:230]):+.1f}°',MINT,23,'rm')
    g.line((20,720,1570,720),fill=LINE,width=2)
    text(g,20,755,'The circle marks the knot. Angles use a pre-contact baseline. Wood grain and the overhead peg are tracked independently.',MUTED,20)
    text(g,1570,755,'SE3 Labs  ·  CC BY 4.0',MUTED,17,'rm')
    back.save(ROOT/'wood.png')
if __name__=='__main__':main()
