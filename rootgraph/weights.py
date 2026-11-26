"""Checksum-verified pretrained matching weights."""

from pathlib import Path
import os, urllib.request
from .common import ROOT, sha256, read_json


def ensure_matching_weights():
    """Resolve official RoMa/DINOv2 parameters without changing model definitions."""
    registry = read_json(ROOT / "weights/registry.json")["matching"]
    cache = Path(os.environ.get("ROOTGRAPH_WEIGHT_CACHE", str(ROOT / ".cache/weights")))
    cache.mkdir(parents=True, exist_ok=True)
    result = {}
    for name, item in registry.items():
        dest = cache / item["file"]
        if not dest.exists():
            temp = dest.with_suffix(dest.suffix + ".part")
            with urllib.request.urlopen(item["url"]) as stream, temp.open("wb") as out:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    out.write(block)
            assert sha256(temp) == item["sha256"], "Matching weight checksum mismatch"
            temp.replace(dest)
        assert sha256(dest) == item["sha256"]
        result[name] = dest
    return result
