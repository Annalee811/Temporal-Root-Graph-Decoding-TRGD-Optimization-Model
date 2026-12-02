"""Evaluate complete decoded axes on known reference ownership and fixed spatial partitions."""

from pathlib import Path
import numpy as np
from PIL import Image
from ..common import ROOT, write_json


def bcubed(truth, pred):
    """Pixel-weighted cluster precision/recall; unknown IDs must be excluded upstream."""
    _, a = np.unique(truth, return_inverse=True)
    _, b = np.unique(pred, return_inverse=True)
    k = b.max() + 1
    n = len(a)
    counts = np.bincount(a * k + b, minlength=(a.max() + 1) * k).reshape(a.max() + 1, k)
    squared = counts.astype(float) ** 2
    precision = float((squared / counts.sum(0).clip(1)[None, :]).sum() / n)
    recall = float((squared / counts.sum(1).clip(1)[:, None]).sum() / n)
    return precision, recall, 2 * precision * recall / max(precision + recall, 1e-12)


def evaluate(predictions, reference, output=None):
    """Separate ownership purity/fragmentation from two-state semantic Dice."""
    folder = Path(predictions)
    ref = dict(np.load(reference))
    records = []
    for split in [0, 1, 2]:
        values = []
        counts = np.zeros((2, 3), np.int64)
        nref = 0
        covered = 0
        for t in ["T1", "T2", "T3", "T4"]:
            y = ref[t + "_root_id"]
            domain = ref["spatial_split"] == split
            pred = np.array(Image.open(folder / (t + "_labels.png")))
            owner = np.load(folder / "cache/junction/ownership" / (t + "_axis_owner.npz"))["axis"]
            known = (y >= 0) & domain
            nref += int(known.sum())
            valid = known & (owner >= 0) & (pred > 0)
            covered += int(valid.sum())
            if valid.any():
                p, r, f = bcubed(y[valid], owner[valid])
                values.append([int(valid.sum()), p, r, f])
            if t != "T1":
                g = np.array(Image.open(ROOT / "data/sequence/reference" / (t + "_labels.png")))
                v = np.isin(g, [1, 2]) & domain
                for i, k in enumerate([1, 2]):
                    counts[i] += [
                        ((g == k) & (pred == k) & v).sum(),
                        ((g != k) & (pred == k) & v).sum(),
                        ((g == k) & (pred != k) & v).sum(),
                    ]
        a = np.array(values)
        weights = a[:, 0] / a[:, 0].sum()
        p, r, f = (a[:, 1:] * weights[:, None]).sum(0)
        dice = 2 * counts[:, 0] / (2 * counts[:, 0] + counts[:, 1] + counts[:, 2]).clip(1)
        records.append(
            dict(
                split=split,
                ownership_precision=float(p),
                ownership_recall=float(r),
                ownership_B3_F1=float(f),
                reference_root_pixels=nref,
                covered_reference_pixels=covered,
                ownership_coverage=covered / max(nref, 1),
                existing_root_Dice=float(dice[0]),
                new_root_Dice=float(dice[1]),
                macro_Dice=float(dice.mean()),
                semantic_counts=counts.tolist(),
            )
        )
    if output:
        write_json(
            output,
            dict(
                scope="Known supervised ownership regions in one development sequence; no complete-instance or independent tracking claim.",
                metrics=records,
            ),
        )
    return records
