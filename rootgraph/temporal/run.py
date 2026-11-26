"""Paired-period temporal classification on a fixed binary root foreground."""

from pathlib import Path
import numpy as np, torch
from PIL import Image
from .model import TemporalClassifier
from .features import features, predict
from ..common import (
    ROOT,
    sequence,
    rgb,
    mask,
    read_json,
    write_json,
    save_labels,
    save_overlay,
    sha256,
)


def project(probability, method="latent_argmax"):
    """Project auxiliary evidence channels to existing-root and new-root scores."""
    existing = (
        probability[0] + probability[2]
        if method == "marginal"
        else np.maximum(probability[0], probability[2])
    )
    scores = np.stack([existing, probability[1]])
    return scores / scores.sum(0, keepdims=True).clip(1e-12)


def classify(manifest, segmentation, output, weights=None, threads=4, projection="latent_argmax"):
    """Use only observed RGB frames and their matching segmentation probabilities."""
    meta, frames = sequence(manifest)
    segmentation = Path(segmentation)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    ev = output / "evidence"
    ev.mkdir(exist_ok=True)
    bindings = read_json(segmentation / "inputs.json")
    bound = {x["period"]: x for x in bindings["frames"]}
    torch.set_num_threads(threads)
    net = TemporalClassifier()
    net.load_state_dict(
        torch.load(
            weights or ROOT / "weights/temporal_classifier.pt",
            map_location="cpu",
            weights_only=True,
        )["state_dict"]
    )
    net.eval()
    previous = None
    records = []
    for f in frames:
        t = f["period"]
        im = rgb(f["path"])
        assert bound[t]["RGB_SHA256"] == f["sha256"]
        p = np.load(segmentation / (t + "_probability.npz"))["probability"]
        gate = mask(segmentation / (t + "_mask.png")) > 0
        assert np.array_equal(gate, p >= 0.5) and gate.shape == im.shape[:2]
        if previous is None:
            latent = np.full((3, *gate.shape), 1 / 3, np.float32)
            anchor = np.where(gate, 4, 0).astype("uint8")
            labels = np.where(gate, 1, 0).astype("uint8")
        else:
            oldim, oldp, oldgate = previous
            assert oldim.shape == im.shape
            feat = features(oldim, im, oldp, p, oldgate, gate).astype(np.float16).astype(np.float32)
            h, w = gate.shape
            if min(h, w) < 256:
                feat = np.pad(
                    feat, ((0, max(0, 256 - h)), (0, max(0, 256 - w)), (0, 0)), mode="edge"
                )
            latent = predict(net, feat, torch.device("cpu"), batch=4)[:, :h, :w]
            anchor = np.where(gate, latent.argmax(0) + 1, 0).astype("uint8")
            labels = np.where(gate, project(latent, projection).argmax(0) + 1, 0).astype("uint8")
            del feat
        np.savez_compressed(ev / (t + "_latent.npz"), probability=latent.astype(np.float16))
        Image.fromarray(anchor).save(ev / (t + "_anchor.png"))
        save_labels(output / (t + "_labels.png"), labels)
        save_overlay(output / (t + "_overlay.png"), im, labels, previous is None)
        records.append(
            dict(
                period=t,
                RGB_SHA256=f["sha256"],
                foreground_difference_pixels=int(((labels > 0) != gate).sum()),
            )
        )
        previous = (im, p, gate)
    write_json(
        output / "inputs.json",
        dict(
            position=meta["position"],
            weights_SHA256=sha256(weights or ROOT / "weights/temporal_classifier.pt"),
            projection=projection,
            frames=records,
        ),
    )
    return records
