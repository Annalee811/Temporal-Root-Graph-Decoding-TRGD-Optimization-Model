"""Sequence metadata, immutable image binding and lossless label output."""

from pathlib import Path
import hashlib, json, csv
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
CLASSES = {0: "background", 1: "existing_root", 2: "new_root"}


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1048576), b""):
            h.update(b)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def sequence(path):
    """Resolve observed dates without inserting images for missing periods."""
    path = Path(path).resolve()
    meta = read_json(path)
    frames = []
    for frame in meta["frames"]:
        t = frame["period"]
        assert t in ["T1", "T2", "T3", "T4"]
        p = (path.parent / frame["image"]).resolve()
        assert p.is_file()
        frames.append(dict(period=t, path=p, sha256=sha256(p)))
    assert len(frames) >= 2 and len({f["period"] for f in frames}) == len(frames)
    frames.sort(key=lambda f: int(f["period"][1:]))
    return (meta, frames)


def rgb(path):
    return np.array(Image.open(path).convert("RGB"))


def mask(path):
    return np.array(Image.open(path))


def save_labels(path, labels):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    assert np.isin(labels, [0, 1, 2]).all()
    Image.fromarray(labels.astype("uint8")).save(path)


def save_overlay(path, image, labels, baseline=False):
    out = image.copy()
    palette = np.array([[0, 0, 0], [55, 118, 185], [230, 159, 0]], np.uint8)
    use = labels > 0
    col = palette[labels[use]]
    if baseline:
        col = np.full_like(col, 255)
    out[use] = (image[use] * 0.25 + col * 0.75).astype("uint8")
    Image.fromarray(out).save(path)
