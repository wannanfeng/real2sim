"""Independent camera and first-frame sources for reset registration.

Only t=0 is exposed. Geometry fitting, solver results, and future grasp locations
never enter the camera model. All world-space lengths in this module use mm.
"""
from functools import lru_cache
import hashlib
import os
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from experiments.io import ROOT, load, sha
from experiments.new_press import video
from v11 import hang, press, sensors, watch


def image_digest(rgb):
    return hashlib.sha256(rgb.tobytes()).hexdigest()


class Camera:
    """OpenCV Brown projection and back-projection to a known horizontal plane."""

    def __init__(self, intrinsic, distortion, rotation, translation):
        self.k = np.asarray(intrinsic, float)
        self.d = np.asarray(distortion, float)
        self.r = np.asarray(rotation, float)
        self.t = np.asarray(translation, float)
        self.eye = -self.r.T @ self.t

    def _brown(self, x, y):
        k1, k2, p1, p2, k3 = self.d
        r = x*x+y*y
        radial = 1+r*(k1+r*(k2+r*k3))
        return radial, 2*p1*x*y+p2*(r+2*x*x), 2*p2*x*y+p1*(r+2*y*y)

    def project(self, xyz):
        x, y, z = (np.atleast_2d(xyz) @ self.r.T + self.t).T
        if (z <= 0).any():
            raise ValueError("Landmark behind the camera")
        x, y = x/z, y/z
        scale, a, b = self._brown(x,y)
        return np.c_[x*scale+a, y*scale+b]*self.k.diagonal()[:2]+self.k[:2, 2]

    def rays(self, uv):
        u, v = ((np.atleast_2d(uv)-self.k[:2, 2])/self.k.diagonal()[:2]).T
        x, y = u.copy(), v.copy()
        for _ in range(12):
            scale, a, b = self._brown(x,y)
            x, y = (u-a)/scale, (v-b)/scale
        return np.c_[x, y, np.ones(len(x))] @ self.r

    def plane(self, uv, z):
        rays = self.rays(uv)
        distance = (np.asarray(z)-self.eye[2])/rays[:, 2]
        if (distance <= 0).any() or not np.all(np.isfinite(distance)):
            raise ValueError("Landmark ray misses support plane")
        return self.eye + distance[:, None]*rays


def cameras(task, ep):
    """Station calibration and unedited first-sample FK, independent of the candidate."""
    from scripts.real2sim import yam
    if task == 5:
        folder = hang.CORE
        station = load(folder/"station.json")
        top = load(hang.DATA/"registration.json")
        yaw = top["yaw_deg"]
        world = load(folder/"world.json")
        source = hang.DATA
    else:
        folder = press.CORE
        station = load(folder/"station.json" if task == 17 else watch.CORE/"station39.json")
        top = station["desk_cameras"][station["table_group"]]
        yaw = station["yaw_deg"]
        world = load(folder/"world.json" if task == 17 else watch.CORE/"world39.json")
        source = press.packet(ep) if task == 17 else watch.source(ep)
    cal = load(folder/"cameras.json")["stations"]["se3-labs-yam-3"]["cameras"]
    cams = dict(overhead=Camera(station["topdown_K"], station["topdown_distortion"],
                                top["world_to_camera_R"], top["world_to_camera_t_mm"]))
    with np.load(source/"obs.npz", allow_pickle=False) as obs:
        q = obs["q"][:1]
    # Same YAM MJCF station origins as the active arm model. No pose fit here.
    doc = yam.ET.ElementTree(yam.ET.fromstring("<mujoco " + yam.XML.read_text().split("<mujoco ", 1)[1]))
    spacing = -yam.node(doc.find('.//body[@name="right_base"]'))[1,3]
    base = np.array([[(1.2+s*spacing)/2,0.,0.] for s in (-1,1)])+world["offset"]
    frames = yam.robot(q,base)[0]
    for i, side in enumerate(["left","right"]):
        m = frames[side+"_camera"][0]
        rz = Rotation.from_euler("z",yaw[i],degrees=True).as_matrix()
        eye = 1000*(base[i]+rz@(m[:3,3]-base[i]))
        r = (rz@m[:3,:3]).T
        key = "wrist_"+side
        lens = cal[key]["views"]["left"]
        cams[key] = Camera(lens["K"],lens["distortion"],r,-r@eye)
    return cams


@lru_cache(maxsize=32)
def _verified(path, expected, modified):
    return sensors._checked(path,expected)


@lru_cache(maxsize=4)
def _index(root):
    return sensors._index(root)


def first_image(task, ep, name):
    """Read the original signal or its local recorded array. No renderer frames."""
    if task == 5:
        meta = load(hang.DATA/"episode.json")
    elif task == 39:
        meta = load(watch.source(ep)/"video-index.json")
    else:
        if name == "topdown_left":
            path = press.packet(ep)/"initial.npy"
            expected = load(press.SOURCE/"evidence.json")["packets"][str(ep)]["initial.npy"]
            if sha(path) != expected:
                raise ValueError("Changed initial overhead image")
            return np.load(path,allow_pickle=False)
        meta = load(press.packet(ep)/"metadata.json")
    if meta["episode_index"] != ep:
        raise ValueError("Mismatched episode")
    root = Path(os.environ.get("ROBO_HF", ROOT.parents[1]/"hf_datasets/real-robodojo-teleop-500"))
    file, offset = video(meta,name)
    path = root/file
    _verified(path,_index(root)[file],path.stat().st_mtime_ns)
    return sensors._decode(path,offset,[0],name.endswith("_depth"))[0]


def support(cam, depth):
    """Robust measurement on the central tabletop from a wrist depth image.

    Sample a fixed grid away from the fingertips. Find the dominant horizontal
    layer within the station envelope. No candidate table height is used.
    """
    v, u = np.mgrid[32:311:4, 32:607:4]
    use = (v < 256) | ((u > 200) & (u < 428))
    v, u = v[use], u[use]
    d = depth[v,u]
    xyz = cam.eye + cam.rays(np.c_[u,v])*d[:,None]
    z = xyz[(d > 0) & ((xyz[:,:2] > [35,35]) & (xyz[:,:2] < [1165,575])).all(1)
            & (abs(xyz[:,2]) < 35),2]
    if not len(z):
        return dict(n=0)
    hist, edges = np.histogram(z,bins=np.arange(-36.,37.))
    peak = edges[np.argmax(np.convolve(hist,np.ones(9),mode="same"))]+.5
    cluster = z[abs(z-peak) <= 9.]
    return dict(n=len(cluster), fraction=len(cluster)/len(z), median_mm=float(np.median(cluster)),
                mad_mm=float(np.median(abs(cluster-np.median(cluster)))))


# SHA-256 of raw 640x360 RGB24 frame zero (overhead, left wrist, right wrist).
# These identify manual observations, not simulated views. Changing the image
# requires reannotation, not automatic reassignment to another demonstration.
RGB = {
    (5,99): (
        "1021c27062ff64f64fe38907f7ff5d8e4244feac2b11c7789271bee8b81d616c",
        "f191268eef8e361879849871ec9c3957b78b5f7b08574f4274e3f7326855193c",
        "9ad0f31a86723e271dd0c3eaa7ace582c9bafc993e3a283f0234271ca5b097a4"),
    (39,487): (
        "058f7c7528d8ac05d4fbb337f7372928fa430fcaf46ed5f2da761f155c6ca61b",
        "104bbc97c449c96ed78fcd0cbd1439e924c79587094e67dce5ce7c6fdff1ae27",
        "6bd63469dd9919e092f62f5e0892520181ae2c51bcdc0ca3c0aca3bdd4a86bab"),
    (39,486): (
        "83033c610d05e3ddb4dcd0775a29bfd63d90d38749dea83b78367e65c9b02a9a",
        "3a348da6c1a2952c7d476368969c8c82ed225854e61ce2fd793256f689175a7e",
        "4c4aa5d10b41139fc075fbee5fe3c78edd0c6d038c9c81d6ea61b36620fc3aeb"),
}


DEPTH = {
    (5,99): ("4026f5ff978e0b78999cd23f1b68ad2d16cd14ae92815220d5e7e08b9e6bab52",
             "e5074803a2060e78c67cbd2423d072f274c4b68a9379bee5f422fb295fadf2ec"),
    (39,487): ("53c5c8b25348d081b066aa43f45900c55579839e8c4a00d8a91d519f38f648f8",
               "8fd95177f7f7f58b7713853c9bb59700ed86cd64c9b33f8603a9ab02e227c408"),
    (39,486): ("c2de3b224fa99cacd11feb6ced015f9c7fe4b763a64749dd5cae09ac2f637c02",
               "d8d0250e9ea008c3cd155f4e59dabd7fd2b1d26f88b96e4bd4ee5f1ddc9410e1"),
}


def _wrist_cap(frame, side):
    # The two outer caps are fully in the corresponding wrist views. The cyan
    # cap at the edge is truncated. Never extrapolate its center from a sliver.
    r,g,b = frame.astype(float).transpose(2,0,1)
    rows, cols = np.indices(r.shape)
    color = ((g-r>10)&(g-b>8)) if side=="left" else ((b-r>35)&(b-g>15))
    mask = color & (rows>130)&(rows<325)&(cols>125)&(cols<510)
    from scipy.ndimage import label
    labels,n = label(mask)
    if not n:
        raise ValueError("Missing wrist cap region")
    v,u = np.where(labels==np.argmax(np.bincount(labels.ravel())[1:])+1)
    if not 3000 <= len(v) <= 11500 or np.ptp(u)>150 or np.ptp(v)>140:
        raise ValueError("Ambiguous wrist cap region")
    return [float(u.mean()),float(v.mean())]


def _point(name, local_z, pixel, **kwargs):
    return dict(name=name,local_z=local_z,uv=pixel,**kwargs)


def _press(ep, images):
    from experiments.new_press import cap_centers
    folder = press.packet(ep)
    # Same frozen F0 sources used for first-frame registration, not layout.json.
    anchors = load(folder/"anchors.json")
    if sha(folder/"anchors.json") != load(press.SOURCE/"evidence.json")["packets"][str(ep)]["anchors.json"]:
        raise ValueError("Changed source annotations")
    if "overhead" in images:
        caps = cap_centers(images["overhead"])
        if not np.allclose(caps,anchors["cap_centers_px"],atol=1.e-6):
            raise ValueError("Mask disagrees with pinned cap centers")
    else:
        caps = anchors["cap_centers_px"]
    # SDK cap Z extent is [24.5,40.0] mm, numeral strokes are approximations.
    marks = [_point(name,32.25,caps[i],source="F0 cap color mask",symmetry="round",cap=i+3)
             for i,name in enumerate(press.BUTTONS)]
    for i,side in [(0,"left"), (2,"right")]:
        key = "wrist_"+side
        if key in images:
            try:
                marks[i]["wrist"] = (key,_wrist_cap(images[key],side))
            except ValueError as err:
                marks[i]["missing"] = str(err)
    marks.extend(_point(name,3.,uv,source="F0 manually read numeral center",symmetry="passive")
                 for name,uv in zip(["left_card","middle_card"],anchors["numerals_px"],strict=True))
    return marks


def _mugs():
    from v11.fit_hang import RACK, RIMS
    # Coordinates in mm in the immutable SDK frame. Base, cap and 4 peg tips
    # from common.pegs()[[0,1,4,5],1]. A handle point approximates the outside
    # arc at mid-height. The wrist landmarks were read independently on F0.
    features = [[0,0,320],[80.15,0,137.15],[-82.15,0,160.7],[83.2,0,292.25],[-83.9,0,310.85]]
    source = "F0 rack center, cap and four pegs, cup rims (v11.fit_hang), manual handle and wrist centers"
    return [
        _point("rack",10.,RACK[0],source=source,wrist=("wrist_right",[316,154]),
               features=features,feature_uv=RACK[1:]),
        _point("white_mug",95.,RIMS[0],source=source,wrist=("wrist_left",[202,151]),
               features=[[66,0,58]],feature_uv=[[204,233]]),
        _point("pink_mug",95.,RIMS[1],source=source,wrist=("wrist_right",[161,268]),
               features=[[66,0,58]],feature_uv=[[413,245]])]


def _watch(ep, top):
    from v11.fit_watch import _marks
    if ep == 487:
        record = _marks(ep)
        data = record["landmarks"]
        centers,ends,bins = (data[k] for k in ("pts","ends","bins"))
        source = record["source"]
        wrist = {5:("wrist_right",[509,303]),6:("wrist_right",[465,236]),
                 7:("wrist_right",[112,271])}
        missing = {}
        # Front lip corners. Rims on the outside are truncated, so use visible
        # corners only. Each tuple contains the wrist side and local signs.
        rims = [("left",1,-1,[360,80]),("left",-1,-1,[404,92]),("right",-1,-1,[278,73])]
    else:
        # Pixel centers read from F0 only. Gripper and cable occlude the yellow
        # watch face. Its two visible ends constrain direction only weakly.
        centers = [[132,262],[154,255],[138,231],[136,286],[370,176],[376,229],[318,241],None]
        bins = [[[136,135],[228,136],[222,201],[119,194]],
                [[239,144],[335,131],[347,186],[244,204]],
                [[419,150],[518,171],[518,231],[411,210]]]
        ends = [[[336,259],[400,211]],[[313,287],[322,209]],None]
        source = "F0 manual visible centers, strap axes and rim corners"
        wrist = {5:("wrist_right",[210,203]),6:("wrist_left",[578,299])}
        missing = {7:"Yellow watch case occluded by gripper"}
        rims = [("left",1,-1,[254,126]),("left",-1,-1,[362,141]),("right",-1,-1,[332,42])]
    marks = []
    for i,name in enumerate(watch.NAMES):
        if i<8:
            # The watch root is the case pivot, not the worktop origin.
            mark = _point(name,[16,16,44,44,44,6,5.7,5.7][i],centers[i],source=source)
            if i < 5:
                mark["missing"] = "Asymmetric body yaw unresolved in the small overhead mask"
            else:
                if ends[i-5] is not None:
                    mark.update(ends=ends[i-5],wrist=wrist.get(i))
                if i in missing:
                    mark["missing"] = missing[i]
        else:
            corners = top.plane(bins[i-8],110.)
            middle = corners.mean(axis=0)
            side, sx, sy, pixel = rims[i-8]
            mark = _point(name,110.,top.project(middle)[0],source=source,corners=bins[i-8],
                          wrist=("wrist_"+side,pixel),wrist_local=[142.5*sx,85.*sy,110.])
        marks.append(mark)
    return marks


@lru_cache(maxsize=24)
def sources(task,ep):
    """Return a read-only source hypothesis shared by all candidate environments."""
    from v11.evidence import TASKS
    if ep not in TASKS[task]:
        raise ValueError("Unregistered task and episode")
    cams = cameras(task,ep)
    images, receipts, planes, missing = {}, {}, {}, []
    for i,key in enumerate(["overhead","wrist_left","wrist_right"]):
        signal = "topdown_left" if key=="overhead" else key+"_left"
        try:
            frame = first_image(task,ep,signal)
            checksum = image_digest(frame)
            if (task,ep) in RGB and checksum != RGB[task,ep][i]:
                raise ValueError("Frame differs from annotation")
            receipts[signal] = checksum
            images[key] = frame
        except (OSError, ValueError, RuntimeError, KeyError) as err:
            missing.append(signal+" "+type(err).__name__)
        if key != "overhead":
            try:
                depth = first_image(task,ep,key+"_depth")
                checksum = image_digest(depth)
                if (task,ep) in DEPTH and checksum != DEPTH[task,ep][i-1]:
                    raise ValueError("Unexpected first depth frame")
                receipts[key+"_depth"] = checksum
                planes[key] = support(cams[key],depth)
            except (OSError, ValueError, RuntimeError, KeyError) as err:
                missing.append(key+"_depth "+type(err).__name__)
    if task==5:
        marks = _mugs()
    elif task==39:
        marks = _watch(ep,cams["overhead"])
    else:
        marks = _press(ep,images)
    return cams,marks,receipts,planes,missing

