"""Reference surfaces for the registered assets, independent of simulation output."""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import gzip
import hashlib
import json
import zipfile

import numpy as np

from experiments.io import ROOT, load, sha
from v11 import hang, press, watch
from . import asset_geometry as geo

SDK = "99c0a1e212579daa097697104904c58ad17cc158e5f1eb1dba379c6dd8e7387f"
YAM = "f554a32f00d89c45a3df1dc972c82c90bd828dce8002f6343222e9f67a2feaf6"


@dataclass(frozen=True)
class Item:
    name: str
    ids: tuple
    counts: tuple
    mass: tuple
    mu: tuple
    tri: np.ndarray
    source: str
    kind: str = "prop"
    provenance: str = "SDK surface, derived collider"


def _file(path, expected):
    if sha(path) != expected:
        raise ValueError(f"Source pin mismatch for {path.name}")


@lru_cache(maxsize=2)
def _catalog(path, pin):
    with zipfile.ZipFile(path) as package:
        return json.loads(gzip.decompress(package.read("se3labs/sdk/eval/tasks/rests.json.gz")))


def _surface(task, idx, item):
    solid = item["solid"]
    v = np.array(solid["vertices"])
    faces = np.array(solid["triangles"], int)[:, ::-1]
    if task == 5:
        return 1000.*v[faces]
    # The SDK rest pose is applied before the frame handedness conversion.
    pose = item["rests"][0]
    v = (v @ np.array(pose["rotation"]).T+pose["position"])*[1000., -1000., 1000.]
    v[:, 2] -= v[:, 2].min()
    if task == 39 and 5 <= idx <= 7:
        v -= [0., 1., 5.] if idx == 5 else [0., 1.6, 4.3]
    return v[faces]


def _digits(ep):
    from multidemo.press_data import digit_factory
    path = press.packet(ep)/"digits.json"
    _file(path, load(press.SOURCE/"evidence.json")["packets"][str(ep)]["digits.json"])
    return digit_factory(load(path))


def _yam(home):
    from scripts.real2sim import yam
    directory = home/"assets/i2rt"
    inventory = directory/"sources.json"
    _file(inventory, YAM)
    pins = {row["path"]:row["sha"] for row in load(inventory)["files"]}
    # The in-repository FK parser has no USD or solver dependencies. Verify
    # both copies when the mug project has a separate asset installation.
    def verify(path):
        key = str(path.relative_to(ROOT/"assets/i2rt"))
        for file in {path, directory/key}:
            blob = file.read_bytes()
            oid = hashlib.sha1(b"blob "+str(len(blob)).encode()+b"\0"+blob).hexdigest()
            if pins[key] != oid:
                raise ValueError("Robot mesh pin mismatch "+key)
    verify(yam.XML)
    q = np.zeros((1, 14))
    q[0, [6, 13]] = 1.
    frames, files, tcp = yam.robot(q)
    for file in set(files.values()):
        verify(file)
    for arm in ("left", "right"):
        for sign, tip in ((-1, "left"), (1, "right")):
            key = arm+"_tip_"+tip
            raw = np.fromfile(files[key], offset=84,
                              dtype=[("n","<f4",3),("v","<f4",(3,3)),("f","<u2")])
            mat = np.linalg.inv(tcp[arm][0]) @ frames[key][0]
            p = raw["v"].astype(float) @ mat[:3,:3].T + mat[:3,3]
            p -= [sign*(.04695+.0027), 0., -.013]
            yield arm+"_finger_"+str(int(sign > 0)), 1000.*p, files[key].name


def items(task, ep, env):
    """Return a complete inventory, including passive items and the station."""
    if task not in (5, 17, 39):
        raise ValueError("Unsupported reference surfaces")
    params = env["model"]
    home = hang.HOME if task == 5 else ROOT
    wheel = home/"assets/se3labs/0.0.4"/watch.WHEEL.name
    _file(wheel, SDK)
    assets = _catalog(wheel, SDK)[f"ROBODOJO-REAL-{task:02d}"]
    output = []

    def add(name, ids, counts, mass, mu, triangles, label, **kw):
        item = Item(name, tuple(ids), tuple(counts), tuple(mass), tuple(mu), triangles, label, **kw)
        if len(set(map(len, (item.ids, item.counts, item.mass, item.mu)))) != 1:
            raise ValueError("Incomplete physical references "+name)
        output.append(item)

    if task == 5:
        config = hang._params(params)
        pad = 3
        for i, name in enumerate(hang.NAMES):
            key = "wooden_mug_tree_six_pegs" if i == 0 else name
            obj = "rack" if i == 0 else "mug"
            add(name, [i], [8 if i == 0 else 85], [config[obj+"_mass"]],
                [config[obj+"_mu"]], _surface(task, i, assets[key]), "SE3 Labs 0.0.4 / "+key)
    elif task == 17:
        from multidemo.contract import validate_model
        config = dict(load(press.CORE/"world.json"), **validate_model(params))
        pad = 6
        for i, name in enumerate(press.BUTTONS):
            key = name+"_button"
            add(name, [i, i+3], [1, 1], [config["base_mass"], config["cap_mass"]],
                [config["base_mu"], config["cap_mu"]], _surface(task, i, assets[key]),
                "SE3 Labs 0.0.4 / "+key)
        digits = _digits(ep)
        for i, name in enumerate(("left_card", "middle_card"), 10):
            boxes = [geo.box(c, sz, deg) for c, sz, deg in digits(i)]
            add(name, [i], [len(boxes)], [config["number_mass"]], [.63], geo.surface(boxes),
                f"Task 17 packet {ep} / digits.json", kind="primitive",
                provenance="SDK shape unavailable. Passive stroke approximation.")
    else:
        config = watch.settings(params)
        pad = 11
        for i, name in enumerate(watch.NAMES):
            tri = _surface(task, i, assets[name])
            ids = [i]
            counts = [1 if i < 5 else 9]
            mass = [config["mass"][i]]
            if 5 <= i <= 7:
                # Verify individual strap masses in addition to total mass.
                start = 15+8*(i-5)
                ids += list(range(start, start+8))
                counts = [14 if i == 5 else 11]+[1]*7+[2]
                half = 22. if i == 5 else 18.
                for end, n in zip(geo.bounds(tri.reshape(-1, 3))[:, 0], (5, 3)):
                    span = abs(end)-half
                    mass += [.001*span/n*config["strap_density_kg_m"][i-5]]*n
            add(name, ids, counts, mass, [config["mu"][i]]*len(ids), tri, "SE3 Labs 0.0.4 / "+name)
    for k, (name, tri, file) in enumerate(_yam(home)):
        add(name, [pad+k], [11], [.034], [config["grip_mu"]], tri,
            "I2RT efd1e431 / "+file, kind="finger",
            provenance="Vendor STL, derived contact hulls, prescribed finger mass is inactive.")
    add("table", ["Floor"], [2], [None], [config["table_mu"]], geo.surface(geo.table()),
        "Station drawing / two worktop panels", kind="primitive",
        provenance="Registered worktop model. No independent material measurement.")
    return output


@lru_cache(maxsize=1)
def shell_faces():
    """Exact STL triangles in each link frame, omitting only degenerate faces.

    The caller revalidates all source files against the I2RT manifest in
    items() before reading this cache. The two stations share the same pins.
    """
    from scripts.real2sim import yam
    _, files, _ = yam.robot(np.zeros((1, 14)))
    names = [side+"_"+part for parts in [
        ("link1", "link2", "link3", "gripper", "camera"), ("base", "link4", "link5")]
        for side in ("left", "right") for part in parts]
    out = {}
    for key in names:
        f = files[key]
        v = np.fromfile(f, offset=84, dtype=[("n","<f4",3),("v","<f4",(3,3)),("f","<u2")])["v"]
        a, b, c = v.transpose(1, 0, 2)
        mask = np.linalg.norm(np.cross(b-a, c-a), axis=1) > 1.e-13
        out[key] = v[mask]
    return out
