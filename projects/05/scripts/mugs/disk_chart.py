"""Compare apparent displacement of the disk centre relative to each series' own start."""
from chart import *
from drift_review import report,O
report()
im=Image.new('RGB',(1580,515),BG);g=ImageDraw.Draw(im)
raw=np.loadtxt(O/'disk.csv',skiprows=1,delimiter=',')
text(g,42,48,'Base translation    /    Right wrist',INK,30)
for x,c,t in [(735,GOLD,'Real fit'),(925,GRAIN,'Fixed point'),(1130,OLD,'Initial'),(1330,MINT,'Revised')]:
    label(g,x,48,t,c)
signals=[]
for k,c in [(1,GOLD),(6,OLD),(10,MINT),(4,GRAIN)]:
    val=raw[:,k:k+2];v=np.zeros(580)
    v[529:]=np.linalg.norm(val-val[:4].mean(0),axis=1)
    signals.append((v,c))
panel(im,(42,100,1496,292),None,signals,'Center displacement since contact  ·  px',529,579,-.45,10,[0,2,4,6,8,10],24)
text(g,42,428,'Real center shift 0.8 px, initial simulation 5.0 px, revision 8.8 px. Rotation improved while sliding increased.',INK,22)
text(g,42,472,'Origin is the F529–532 mean. Project the top center using calibration and joint data. The fixed point isolates camera motion.',MUTED,20)
im.save(O/'disk.png')
