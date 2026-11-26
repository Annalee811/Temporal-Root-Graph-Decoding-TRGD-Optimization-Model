"""Apply the binary network on native pixels and bind probability maps to RGB hashes."""

from pathlib import Path
import numpy as np, torch
from PIL import Image
from .model import RootSegmenter
from .inference import predict_image
from ..common import ROOT, sequence, rgb, mask, write_json, sha256


def load_model(weights=None, threads=4):
    torch.set_num_threads(threads)
    net = RootSegmenter().to(memory_format=torch.channels_last)
    ck = torch.load(
        weights or ROOT / "weights/segmentation.pt", map_location="cpu", weights_only=True
    )
    net.load_state_dict(ck["state_dict"])
    return net.eval()


def segment(manifest, output, weights=None, threads=4):
    """Export native-size root probabilities, binary masks and RGB input bindings."""
    meta, frames = sequence(manifest)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    net = load_model(weights, threads)
    records = []
    for f in frames:
        t = f["period"]
        im = rgb(f["path"])
        p = predict_image(net, im, 8)
        domain = meta.get("common_domain")
        p = (
            np.where(mask(Path(manifest).resolve().parent / domain) > 0, p, 0).astype("float32")
            if domain
            else p
        )
        m = p >= 0.5
        np.savez_compressed(output / (t + "_probability.npz"), probability=p)
        Image.fromarray(m.astype("uint8") * 255).save(output / (t + "_mask.png"))
        records.append(
            dict(
                period=t,
                RGB_SHA256=f["sha256"],
                width=im.shape[1],
                height=im.shape[0],
                root_pixels=int(m.sum()),
                mask_SHA256=sha256(output / (t + "_mask.png")),
            )
        )
    write_json(
        output / "inputs.json",
        dict(
            position=meta["position"],
            weights_SHA256=sha256(weights or ROOT / "weights/segmentation.pt"),
            window=250,
            stride=188,
            threshold=0.5,
            frames=records,
        ),
    )
    return records
