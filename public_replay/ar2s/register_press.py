"""Frame-zero color registration for the fixed three-button rig."""
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import label
from .registration import CLICKS


def locate(rgb, x, y, radius, filter_rgb, min_area):
    r,g,b=np.asarray(rgb,dtype=float)[y-radius:y+radius,x-radius:x+radius].transpose(2,0,1)
    labels,n=label(filter_rgb(r,g,b))
    counts=np.bincount(labels.ravel(),minlength=2)
    best=int(counts[1:].argmax()+1)
    if counts[best]<min_area:
        raise ValueError('Ambiguous frame-zero color. Supply explicit independent annotations.')
    row,col=np.where(labels==best)
    if 0 in (min(row),min(col)) or 2*radius-1 in (max(row),max(col)):
        raise ValueError('Truncated frame-zero component')
    return [round(x-radius+float(col.mean()),2),round(y-radius+float(row.mean()),2)]


def detect(folder):
    """One camera/table fit shared with the calibration episode. Never reads actions."""
    image=Image.open(Path(folder)/'topdown_left.png').convert('RGB')
    if image.size!=(640,360):
        raise ValueError('Different overhead stream geometry')
    table,marks=CLICKS[159]
    masks=dict(left_button=lambda r,g,b:(g-b>22)&(g-r>3),
               middle_button=lambda r,g,b:(g-r>44)&(g>72)&(b-g<18),
               confirm_button=lambda r,g,b:(b-r>39)&(b-g>12)&(g>37))
    points={}
    for name,(x,y,h,a) in marks.items():
        if name in masks:
            uv=locate(image,x,y,27,masks[name],180)
        else:
            # The natural wood digits are often nearly invisible against the desk.
            # Use the calibrated card slots, not a noisy segmented centroid.
            uv=[x,y]
        points[name]=uv+[h,a]
    return [table,points]
