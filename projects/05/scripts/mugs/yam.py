"""FK from I2RT's YAM station MJCF. SI, right-handed stage +X right, +Y away, +Z up."""

from pathlib import Path
import numpy as np
import xml.etree.ElementTree as ET
from scipy.spatial.transform import Rotation as Rot

ROOT = Path(__file__).resolve().parents[2]
XML = (
    ROOT
    / "assets/i2rt/i2rt/robot_models/station/yam_station_linear_4310_d405/yam_station_linear_4310_d405.xml"
)


def el(x, key, default):
    return np.fromstring(x.get(key, default), sep=" ")


def xf(pos, rot=np.eye(3)):
    t = np.eye(4)
    t[:3, :3] = rot
    t[:3, 3] = pos
    return t


def node(x):
    return xf(
        el(x, "pos", "0 0 0"), Rot.from_quat(np.roll(el(x, "quat", "1 0 0 0"), -1)).as_matrix()
    )


def robot(q, bases=((0.27, 0.055, 0), (0.93, 0.055, 0))):
    doc = ET.ElementTree(ET.fromstring("<mujoco " + XML.read_text().split("<mujoco ", 1)[1]))
    meshes = {
        e.get("name"): (XML.parent / e.get("file")).resolve() for e in doc.findall(".//asset/mesh")
    }
    T = {}
    files = {}
    frames = {}
    n = len(q)

    def rec(b, parent, side, offset):
        k = b.get("name")
        mat = parent @ node(b)
        j = b.find("joint")
        if j is not None:
            axis = el(j, "axis", "0 0 1")
            I = int(j.get("name").split("joint")[-1])
            h = np.repeat(np.eye(4)[None], n, axis=0)
            if I <= 6:
                h[:, :3, :3] = Rot.from_rotvec(
                    axis[None, :] * q[:, offset + I - 1 : offset + I]
                ).as_matrix()
            else:
                h[:, :3, 3] = axis[None, :] * np.clip(q[:, offset + 6 : offset + 7], 0, 1) * 0.04695
            mat = mat @ h
        for site in b.findall("site"):
            if site.get("name") == "tcp_" + side:
                T[side] = mat @ node(site)
        g = b.find("geom")
        if g is not None:
            frames[k] = np.broadcast_to(mat @ node(g), (n, 4, 4)).copy()
            files[k] = meshes[g.get("mesh")]
        for child in b.findall("body"):
            rec(child, mat, side, offset)

    for i, side in enumerate(["left", "right"]):
        base = doc.find(f'.//body[@name="{side}_base"]')
        base.set("pos", "0 0 0")
        rec(base, xf(bases[i], Rot.from_euler("z", 90, degrees=True).as_matrix()), side, i * 7)
    return frames, files, T


