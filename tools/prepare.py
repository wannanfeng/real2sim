"""Acquire and verify the inputs for one registered strict-state study.

Uses the standard library only. No downloaded module is installed or executed.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import time
from urllib.error import URLError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".deps" / "real-robodojo-teleop-500"
MUG = ROOT / "projects/05"
ENDPOINT = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
HF = ENDPOINT + "/datasets/se3labs/real-robodojo-teleop-500/resolve/"
WHEEL = "se3labs-0.0.4-py3-none-any.whl"
SDK = Path("se3labs/0.0.4")


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def checked(path, expected):
    if not path.is_file() or digest(path) != expected:
        raise ValueError(f"Missing or incorrect SHA-256 for {path}")
    return path


def fetch(url, target):
    """Retry temporary transport failures, always writing into a staging area."""
    for attempt in range(3):
        try:
            req = Request(url, headers={"User-Agent": "Real2Sim-research/16.2"})
            with urlopen(req, timeout=180) as response, target.open("wb") as file:
                shutil.copyfileobj(response, file, length=1024*1024)
            return
        except (URLError, TimeoutError, ConnectionError):
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)


def install(dest, expected, source, offline):
    """Verify before publication. Never replace a conflicting local input."""
    if dest.exists() or dest.is_symlink():
        checked(dest, expected)
        return
    if offline and not isinstance(source, Path):
        raise FileNotFoundError(f"Offline mode needs {dest}")
    dest.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=dest.parent) as staging:
        part = Path(staging) / "payload"
        if isinstance(source, Path):
            shutil.copyfile(source, part)
        else:
            fetch(source() if callable(source) else source, part)
        checked(part, expected)
        try:
            os.link(part, dest)
        except FileExistsError:
            checked(dest, expected)


def sdk_url(name, expected):
    package = name.split("-")[0].replace("_", "-")
    with urlopen(f"https://pypi.org/pypi/{package}/0.0.4/json", timeout=60) as response:
        data = json.load(response)
    wheel, = [r for r in data["urls"] if r["filename"] == name
              and r["digests"]["sha256"] == expected and r["packagetype"] == "bdist_wheel"]
    return wheel["url"]


def assets(task, source, offline):
    pin = read(ROOT / "examples/experiment/asset_pins.json")
    meta = ROOT / "resources/i2rt-files.json"
    checked(meta, "f554a32f00d89c45a3df1dc972c82c90bd828dce8002f6343222e9f67a2feaf6")
    if read(meta)["revision"] != pin["robot"]:
        raise ValueError("Wrong I2RT revision")
    pairs = {Path("i2rt") / k: v for k, v in pin["model"].items()}
    pairs[Path("i2rt/sources.json")] = digest(meta)
    pairs[SDK / WHEEL] = pin["wheel_sha256"]
    if task == 5:
        for name, checksum in read(MUG / "data/manifest.json").items():
            if name.startswith("assets/"):
                rel = Path(name).relative_to("assets")
                if rel in pairs and pairs[rel] != checksum:
                    raise ValueError(f"Inconsistent asset pins for {rel}")
                pairs[rel] = checksum
            else:
                checked(MUG / name, checksum)

    def acquire(item):
        rel, expected = item
        dest = ROOT / "assets" / rel
        if rel == Path("i2rt/sources.json"):
            src = meta
        elif source:
            src = source / rel
        elif rel.suffix == ".whl":
            if read(ROOT / "resources/sdk.json")[rel.name] != expected:
                raise ValueError("Wrong SDK archive")
            def src():
                return sdk_url(rel.name, expected)
        else:
            src = ("https://raw.githubusercontent.com/i2rt-robotics/i2rt/"
                   + pin["robot"] + "/" + rel.relative_to("i2rt").as_posix())
        install(dest, expected, src, offline)
        if task == 5:
            install(MUG / "assets" / rel, expected, dest, offline)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(acquire, pairs.items()))
    print(f"Verified {len(pairs)} asset files including the original I2RT license.", flush=True)


def register(cache, catalog):
    # Only the LFS object IDs and recording revision enter the signed sensor index.
    base = cache / ".local"
    base.mkdir(exist_ok=True, parents=True)
    tree = [{"path": key, "lfs": {"oid": val["oid"]}} for key, val in catalog["files"].items()]
    for name, contents in (("repo.json", {"sha": catalog["revision"]}), ("tree.json", tree)):
        file = base / name
        if not file.exists():
            with file.open("x", encoding="utf-8") as stream:
                json.dump(contents, stream)
    index = {r["path"]: r["lfs"]["oid"] for r in read(base / "tree.json") if "lfs" in r}
    if read(base / "repo.json")["sha"] != catalog["revision"] or index != {r["path"]: r["lfs"]["oid"] for r in tree}:
        raise ValueError("Existing recording index differs from this checkout")


def select(task, episode):
    catalog = read(ROOT / "resources/recordings.json")
    file = ROOT / f"examples/v10/task{task}/evidence/{episode}.json"
    if not file.is_file():
        raise ValueError(f"Unregistered task and recording {task}/{episode}")
    packet = read(file)
    if packet["revision"] != catalog["revision"] or (packet["task"], packet["episode"]) != (task, episode):
        raise ValueError("Inconsistent recording identity")
    selected = {}
    for key, checksum in packet["sources"].items():
        if key == "obs.npz":
            local = {5: MUG / "data", 17: ROOT / f"examples/study17/packets/{episode}",
                     39: ROOT / f"examples/experiment/39-{episode}"}[task]
            checked(local / key, checksum)
            continue
        entry = catalog["files"][key]
        if entry["oid"] != checksum or Path(key).is_absolute() or ".." in Path(key).parts:
            raise ValueError("Invalid source " + key)
        selected[key] = entry
    return catalog, selected


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", required=True, type=int, choices=(5, 17, 39))
    p.add_argument("--episode", type=int, required=True)
    p.add_argument("--from-assets", type=Path, help="Local directory containing i2rt/ and se3labs/0.0.4/")
    p.add_argument("--from-dataset", type=Path, help="Verified local RoboDojo mirror to copy from")
    p.add_argument("--offline", action="store_true", help="Never contact the network")
    p.add_argument("--assets-only", action="store_true")
    p.add_argument("--plan", action="store_true", help="List dataset inputs without writes or network requests")
    a = p.parse_args()
    catalog, items = select(a.task, a.episode)
    cache = Path(os.environ.get("ROBO_HF", CACHE)).expanduser().resolve()
    if not ENDPOINT.startswith("https://") and not a.offline and not a.from_dataset:
        p.error("Use an HTTPS endpoint or the offline import mode")
    if a.assets_only:
        items = {}
    total = sum(v["size"] for k, v in items.items() if not (cache / k).is_file())
    print(f"Task {a.task:02d} / Episode {a.episode}    {len(items)} recording files    {total/1e6:.1f} MB missing", flush=True)
    if a.plan:
        for name in items:
            print(name)
        return
    assets(a.task, a.from_assets, a.offline)
    if not items:
        return
    register(cache, catalog)
    for name, rec in items.items():
        src = a.from_dataset / name if a.from_dataset else HF + catalog["revision"] + "/" + name
        print(f"Checking {name}", flush=True)
        install(cache / name, rec["oid"], src, a.offline)
    print("Ready for the study controller. Data directory", cache)


if __name__ == "__main__":
    main()
