"""Small strict JSON and provenance helpers."""
import hashlib
import os
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples" / "experiment"

# The publication uses a checkout-local input cache unless the user supplies a mirror.
os.environ.setdefault("ROBO_HF", str(ROOT/".deps"/"real-robodojo-teleop-500"))


def unique(pairs):
    d = dict(pairs)
    if len(d) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return d


def invalid(value):
    raise ValueError(f"Nonfinite number {value}")


def parse(text):
    return json.loads(text, parse_constant=invalid, object_pairs_hook=unique)


def load(path):
    return parse(Path(path).read_text(encoding="utf-8"))


def plain(value):
    return json.loads(json.dumps(value, default=lambda x: x.tolist(), allow_nan=False))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, allow_nan=False, indent=2, default=lambda x: x.tolist())
        stream.write("\n")


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False,
                                     separators=(",", ":")).encode()).hexdigest()
