"""Numerical form of the observations and protection hypotheses in ACCEPTANCE.md."""
from common import *
N=NAMES[:3]
STAGES=[('A',0,109,0),('B',110,145,0),('C',146,226,0),('D',227,390,0),
        ('E',391,440,1),('F',441,529,1),('G',530,573,1),('H',574,650,1),
        ('I',651,744,2),('J',745,843,2),('K',844,912,2),('L',913,983,2)]
def evidence():
    stages=[]
    for name,a,b,j in STAGES:
        roles={v:('target' if k==j else 'support' if k==0 else 'waiting' if k>j else 'protected')for k,v in enumerate(N)}
        stages.append(dict(id=name,begin=a,end=b,roles=roles))
    spec=dict(objects=N,stages=stages,summarize=['x_mm','y_mm','clearance_mm','tilt_deg','yaw_deg','grip','peg','speed_mm_s'],checks=[])
    def test(i,metric,a,b,lo,hi,src,scope='anchor'):
        spec['checks'].append(dict(object=N[i],metric=metric,begin=a,end=b,lower=lo,upper=hi,source=src,scope=scope))
    for i,end in enumerate([109,390,650]):
        for metric,high in [('drift_mm',10),('tilt_deg',8)]:
            test(i,metric,0,end,0,high,'At rest before approach. The overhead view shows the endpoints. Continuity is assumed.','invariant')
    for i,a,b,n in [(0,123,140,140),(1,426,440,440),(2,735,744,744)]:
        test(i,'grip',a,b,1,1,'Opening and effort plateaus indicate load. Require simultaneous contact on both fingers in each frame.')
        test(i,'clearance_mm',n,n,10,500,'Wrist and overhead views confirm lift-off')
    test(0,'clearance_mm',180,180,20,500,'Right arm carrying the stand')
    test(0,'clearance_mm',220,226,-1,20,'Base descends. Contact in the last few frames is occluded.')
    test(0,'location_error_mm',345,345,0,20,'Overhead F345 base near (588, 312) mm')
    test(0,'yaw_deg',345,345,180,200,'Overhead F345 peg heading along SDK +X')
    test(0,'tilt_deg',245,983,0,8,'Stand remains upright after placement','invariant')
    test(0,'grip',245,983,0,0,'No regrasp of the stand after placement','invariant')
    for i,a,b in [(1,441,573),(2,745,912)]:
        test(i,'grip',a,b,1,1,'Continuous grasp inferred from images and measured opening','invariant')
        test(i,'clearance_mm',a,b,10,600,'Clear of table during transport','invariant')
    test(1,'peg',573,573,1,1,'White handle on peg before release. Occlusion makes the timing an assumption.')
    test(2,'peg',897,907,5,5,'Right wrist view shows the pink handle on peg 5')
    for i,a,k in [(1,650,1),(2,949,5)]:
        test(i,'peg',a,983,k,k,'Peg stays through the handle after release','invariant')
        test(i,'hang',a,983,1,1,'Peg through handle with past contact and no finger, table or base support','invariant')
    return spec
if __name__=='__main__':dump(J/'evidence.json',evidence())
