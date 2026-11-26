"""Native-patch optimization with per-sample loss weights and fixed encoder statistics."""

import math, random
from pathlib import Path
import numpy as np, torch
from PIL import Image
from .model import RootSegmenter, objective
from .inference import predict_image
from ..common import ROOT, read_json, read_csv


def augment(image, target, rng):
    """Apply shared right-angle geometry and RGB-only photometric transforms."""
    k = rng.randrange(4)
    image = np.rot90(image, k)
    target = np.rot90(target, k)
    if rng.random() < 0.5:
        image = np.fliplr(image)
        target = np.fliplr(target)
    if rng.random() < 0.5:
        image = np.flipud(image)
        target = np.flipud(target)
    image = np.clip(image.astype("float32") / 255 * rng.uniform(0.9, 1.1), 0, 1) ** rng.uniform(
        0.9, 1.1
    )
    return (image.copy(), target.copy())


def weighted_objective(logits, targets, valid, rows, mean_weight):
    """Combine topology-aware BCE/Dice with row-configured asymmetric Tversky loss."""
    terms = []
    for i, row in enumerate(rows):
        z, y, v = (logits[i : i + 1], targets[i : i + 1], valid[i : i + 1])
        value = objective(z, y, v)
        coefficient = float(row["tversky_weight"])
        if coefficient:
            p = z.float().sigmoid() * v
            g = y * v
            tp = (p * g).sum()
            fp = (p * (1 - g)).sum()
            fn = ((1 - p) * g).sum()
            value = value + coefficient * (1 - (tp + 1) / (tp + 0.3 * fp + 0.7 * fn + 1))
        terms.append(value * float(row["loss_weight"]) / mean_weight)
    return torch.stack(terms).mean()


def train(
    manifest, validation, output, initial=None, epochs=100, batch_size=8, curves=None, threads=4
):
    """Train all image pairs for a fixed epoch budget and select by parent-grid Dice."""
    cfg = read_json(ROOT / "configs/segmentation.json")
    seed = cfg["seed"]
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    manifest = Path(manifest)
    validation = Path(validation)
    rows = [r for r in read_csv(manifest) if r["split"] == "train"]
    validrows = read_csv(validation)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    model = RootSegmenter().to(memory_format=torch.channels_last)
    if initial:
        model.load_state_dict(
            torch.load(initial, map_location="cpu", weights_only=True)["state_dict"]
        )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg["learning_rate_start"], weight_decay=cfg["weight_decay"]
    )
    mean_weight = np.mean([float(r["loss_weight"]) for r in rows])
    best = -1.0
    trace = []
    accumulation = max(1, 8 // batch_size)
    cache = {
        r["sample_id"]: (
            np.array(Image.open(manifest.parent / r["image"]).convert("RGB")),
            np.array(Image.open(manifest.parent / r["mask"])),
        )
        for r in rows
    }
    for epoch in range(1, epochs + 1):
        lr = (
            cfg["learning_rate_start"]
            + (cfg["learning_rate_peak"] - cfg["learning_rate_start"])
            * (epoch - 1)
            / (cfg["warmup_epochs"] - 1)
            if epoch <= cfg["warmup_epochs"]
            else cfg["learning_rate_final"]
            + (cfg["learning_rate_peak"] - cfg["learning_rate_final"])
            * 0.5
            * (
                1
                + math.cos(
                    math.pi * (epoch - cfg["warmup_epochs"]) / max(1, epochs - cfg["warmup_epochs"])
                )
            )
        )
        for p in optimizer.param_groups:
            p["lr"] = lr
        order = rows.copy()
        random.shuffle(order)
        model.train()
        model.encoder.eval()
        optimizer.zero_grad(set_to_none=True)
        loss_sum = 0
        steps = math.ceil(len(order) / batch_size)
        for step in range(steps):
            rr = order[step * batch_size : (step + 1) * batch_size]
            xx = []
            yy = []
            vv = []
            for row in rr:
                im, gt = augment(*cache[row["sample_id"]], random)
                xx.append(im.transpose(2, 0, 1))
                yy.append((gt == 255).astype("float32"))
                vv.append((gt != 128).astype("float32"))
            x = torch.from_numpy(np.stack(xx).copy()).to(memory_format=torch.channels_last)
            y = torch.from_numpy(np.stack(yy)[:, None])
            v = torch.from_numpy(np.stack(vv)[:, None])
            with torch.autocast("cpu", dtype=torch.bfloat16):
                z = model(x)
            value = weighted_objective(z, y, v, rr, mean_weight)
            size = min(accumulation, steps - step // accumulation * accumulation)
            (value / size).backward()
            loss_sum += float(value.detach()) * len(rr)
            if (step + 1) % accumulation == 0 or step + 1 == steps:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5, error_if_nonfinite=True)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
        model.eval()
        counts = np.zeros(4, np.int64)
        for row in validrows:
            im = np.array(Image.open(validation.parent / row["image"]).convert("RGB"))
            gt = np.array(Image.open(validation.parent / row["mask"]))
            pred = predict_image(model, im, 8) >= 0.5
            g = gt == 255
            v = gt != 128
            counts += np.array(
                [
                    (g & pred & v).sum(),
                    (~g & pred & v).sum(),
                    (g & ~pred & v).sum(),
                    (~g & ~pred & v).sum(),
                ]
            )
        tp, fp, fn, tn = counts
        score = float(2 * tp / (2 * tp + fp + fn))
        trace.append([epoch, loss_sum / len(rows), score, lr])
        checkpoint = dict(state_dict=model.state_dict())
        if score > best:
            best = score
            torch.save(checkpoint, output / "best.pt")
        torch.save(checkpoint, output / "last.pt")
        if curves:
            np.savez_compressed(
                curves,
                epoch=np.array(trace)[:, 0],
                training_loss=np.array(trace)[:, 1],
                validation_Dice=np.array(trace)[:, 2],
                learning_rate=np.array(trace)[:, 3],
            )
    return best
