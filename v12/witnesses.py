"""Observation annotations, separate from the engine and candidate search.

The same observations are used for all candidates. These broad image-derived
bands are review tolerances, not recovered per-frame ground truth. Do not
extrapolate a single view to the rest of the movie.
"""
from collections import defaultdict
import numpy as np
from scipy.spatial.transform import Rotation
from v11.registration import OBJECTS
from experiments.io import load


def check(task,ep,run,cam,p,sub):
    results=defaultdict(list)
    def band(i,f,label,value,bounds,view):
        a,b=bounds
        results[OBJECTS[task][i]].append(dict(frame=f,test=label,value=round(float(value),4),
             range=[a,b],source=view,status="pass" if a<=value<=b else "fail"))
    if (task,ep)==(39,487):
        # Transcribed review anchors from scripts/flex39c/objectsC.py, spec().
        # No values from its earlier B or C physical simulations are used.
        for i,frames in enumerate([[390,418,449,1397],[449,1397],
                                  [218,380,614,758,939,997,1397],[598,744,758,845,997,1397],[799,939,997,1397]]):
            for f in frames:
                z=Rotation.from_quat(p[f*sub,i,3:]).as_matrix()[2,2]
                band(i,f,"posture_deg",np.rad2deg(np.arccos(np.clip(z,-1,1))),
                     (60,120) if i<2 else (0,35),"Wrist or overhead orientation class from the recorded frame")
        for i,start in enumerate([390,442,585,758,950,1010,1268,1332]):
            # Center retention is checked separately from full-geometry containment.
            j=[9,9,8,8,8,10,10,10][i]
            s=p[start*sub:]
            rot=Rotation.from_quat(s[:,i,3:])
            com=np.asarray(load(run/"inertia.json")["com"])[i,:3]
            local=Rotation.from_quat(s[:,j,3:]).inv().apply(s[:,i,:3]+rot.apply(com)-s[:,j,:3])*1000
            miss=np.maximum.reduce((abs(local[:,0])-132.5,abs(local[:,1])-75,-local[:,2],local[:,2]-110))
            # Retention is a guard between sparse observations, not a measured path.
            for index in np.arange(0,len(s),sub):
                seg=miss[index:min(index+sub,len(s))]
                if seg.max()>0:
                    k=int(index+seg.argmax())
                    band(i,start+k/sub,"center outside assigned bin mm",max(0,miss[k]),(0,0),
                         "Annotated release and bin membership. Continuous guard")
                    break
            for f in (start,len(p[::sub])-1):
                band(i,f,"center outside assigned bin mm",max(0,miss[(f-start)*sub]),(0,0),
                     "Recorded placement class. Does not test full geometry")
        for i in (8,9):
            band(i,959,"rim shift direction proxy mm",1000*(p[959*sub,i,0]-p[0,i,0]),
                 (2,28) if i==8 else (1,20),"Overhead rim moves right. Approximate object translation")
            for f in (1058,1170,1332):
                band(i,f,"late drift mm",1000*np.linalg.norm(p[f*sub,i,:2]-p[959*sub,i,:2]),
                     (0,9),"Overhead rim after boxes settle")
        for i,fs in [(5,[1050,1397]),(6,[1252,1397]),(7,[1397])]:
            for f in fs:
                first=15+8*(i-5)
                ends=p[f*sub,[first+4,first+7],:3]
                band(i,f,"strap end link span mm",np.linalg.norm(ends[0]-ends[1])*1000,
                     (155,245) if i==5 else (0,50),"Wrist and overhead. Separated or folded straps, end-link centers")
    if (task,ep)==(5,99):
        # Placed rack foot landmark from the source view in reg.py.
        # Sample only while the disk center is identifiable in overhead footage.
        for f in (339,390,620,972):
            rack=p[f*sub,0]
            point=1000*rack[:3]+Rotation.from_quat(rack[3:]).apply([0,0,10])
            band(0,f,"placed rack foot error px",np.linalg.norm(cam.project(point)[0]-[307,227]),
                 (0,9),"Placed foot landmark in recorded overhead. Broad tolerance for partial occlusion")
    return results
