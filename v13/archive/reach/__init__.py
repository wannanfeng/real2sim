"""Load the original protocol implementation and its unchanged, pinned dependencies."""
from pathlib import Path
__path__.append(str(Path(__file__).resolve().parents[2]))
