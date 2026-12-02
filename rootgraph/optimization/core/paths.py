"""Runtime locations for graph tensors and structural decoder state."""

from pathlib import Path
import csv, hashlib, json, os

WORK = Path(os.environ.get("ROOTGRAPH_WORK", "outputs/graph_cache")).resolve()
ROOT = WORK
OUT = WORK / "joint"
LAST = WORK / "local"
BASE = WORK / "base"
PERIODS = os.environ.get("ROOTGRAPH_PERIODS", "T1,T2,T3,T4").split(",")
SEED = 2026102813


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def js(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def csvout(path, rows):
    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


from ...common import ROOT as PROJECT_ROOT

CONFIG = json.loads((PROJECT_ROOT / "configs/optimization.json").read_text())
if os.environ.get("ROOTGRAPH_DECODER_CONFIG"):
    CONFIG.update(json.loads(Path(os.environ["ROOTGRAPH_DECODER_CONFIG"]).read_text()))
