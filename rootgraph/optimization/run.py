"""Run coupled graph decoding while retaining the exact binary root foreground."""

import os, sys, subprocess
from pathlib import Path
import numpy as np
from PIL import Image
from ..common import sequence, rgb, mask, read_json, save_labels, save_overlay, write_json


def optimize(manifest, segmentation, classification, output):
    """Build one sequence graph and apply all neural and structural constraints."""
    meta, frames = sequence(manifest)
    segmentation = Path(segmentation)
    classification = Path(classification)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    work = output / "cache"
    work.mkdir(exist_ok=True)
    periods = [f["period"] for f in frames]
    os.environ["ROOTGRAPH_WORK"] = str(work.resolve())
    os.environ["ROOTGRAPH_PERIODS"] = ",".join(periods)
    bindings = {f["period"]: f for f in read_json(segmentation / "inputs.json")["frames"]}
    for f in frames:
        assert bindings[f["period"]]["RGB_SHA256"] == f["sha256"]
    from .graph import build

    build(meta["position"], frames, segmentation, classification, work)
    subprocess.run(
        [sys.executable, "-m", "rootgraph.optimization.forward", "--work", str(work)], check=True
    )
    records = []
    for i, f in enumerate(frames):
        t = f["period"]
        gate = mask(segmentation / (t + "_mask.png")) > 0
        states = mask(work / "junction/full" / (t + "_classes.png"))
        assert np.array_equal(states > 0, gate)
        labels = np.where(gate, np.where(states == 2, 2, 1), 0).astype("uint8")
        assert i or not (labels == 2).any()
        save_labels(output / (t + "_labels.png"), labels)
        save_overlay(output / (t + "_overlay.png"), rgb(f["path"]), labels, i == 0)
        records.append(
            dict(
                period=t,
                root_pixels=int(gate.sum()),
                existing_root_pixels=int((labels == 1).sum()),
                new_root_pixels=int((labels == 2).sum()),
                foreground_difference_pixels=0,
            )
        )
    write_json(
        output / "summary.json",
        dict(
            position=meta["position"],
            classes={"0": "background", "1": "existing_root", "2": "new_root"},
            frames=records,
        ),
    )
    return records
