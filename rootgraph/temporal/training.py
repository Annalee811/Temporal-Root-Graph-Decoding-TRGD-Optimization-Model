"""Two-state temporal supervision with fixed foreground and class-focused spatial sampling."""

from pathlib import Path
import numpy as np, torch
from PIL import Image
from .model import TemporalClassifier, loss
from .features import features
from ..common import ROOT, sequence, rgb, mask, read_csv, read_json


def semantic_logits(logits):
    """Project auxiliary channels onto existing-root and new-root semantic scores."""
    return torch.stack([torch.maximum(logits[:, 0], logits[:, 2]), logits[:, 1]], 1)


def train(
    manifest, pairs, segmentation, targets, output, initial=None, epochs=100, threads=4, curves=None
):
    """Train temporal, boundary, neighborhood and skeleton-path objectives on image pairs."""
    cfg = read_json(ROOT / "configs/classification.json")
    seed = cfg["seed"]
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    sampler = np.random.default_rng(seed)
    meta, frames = sequence(manifest)
    rows = read_csv(pairs)
    tr = [r for r in rows if r["split"] == "train"]
    va = [r for r in rows if r["split"] == "val"]
    segmentation = Path(segmentation)
    targets = Path(targets)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    images = {f["period"]: rgb(f["path"]) for f in frames}
    gate = {t: mask(segmentation / (t + "_mask.png")) > 0 for t in images}
    prob = {t: np.load(segmentation / (t + "_probability.npz"))["probability"] for t in images}
    target = {
        t: mask(targets / (t + "_labels.png"))
        for t in images
        if (targets / (t + "_labels.png")).exists()
    }
    cache = {}
    for previous, current in zip(frames, frames[1:]):
        a, b = (previous["period"], current["period"])
        cache[b] = features(images[a], images[b], prob[a], prob[b], gate[a], gate[b]).astype(
            np.float16
        )

    def patch(r, augment=False):
        x, y = (int(r["x"]), int(r["y"]))
        t = r["current"]
        f = cache[t][y : y + 256, x : x + 256].astype("float32")
        g = target[t][y : y + 256, x : x + 256].copy()
        g[~gate[t][y : y + 256, x : x + 256]] = 255
        if augment:
            k = int(rng.integers(4))
            f = np.rot90(f, k)
            g = np.rot90(g, k)
            if rng.integers(2):
                f = np.fliplr(f)
                g = np.fliplr(g)
            if rng.integers(2):
                f = np.flipud(f)
                g = np.flipud(g)
            for sl in [slice(0, 3), slice(3, 6)]:
                f[:, :, sl] = np.clip(f[:, :, sl] * float(rng.uniform(0.95, 1.05)), 0, 1)
        return (f.transpose(2, 0, 1).copy(), g.copy())

    count = np.zeros(2)
    pools = {1: [], 2: []}
    for i, r in enumerate(tr):
        _, g = patch(r)
        for k in [1, 2]:
            count[k - 1] += (g == k).sum()
            pools[k].extend([i] if (g == k).any() else [])
    assert count.min() > 0
    weights = torch.from_numpy(np.clip(np.sqrt(count.max() / count), 1, 12).astype("float32"))
    net = TemporalClassifier()
    if initial:
        net.load_state_dict(
            torch.load(initial, map_location="cpu", weights_only=True)["state_dict"]
        )
    optimizer = torch.optim.AdamW(
        net.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"]
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, epochs, eta_min=cfg["minimum_learning_rate"]
    )
    best = -1.0
    trace = []
    for epoch in range(1, epochs + 1):
        order = sampler.permutation(len(tr)).tolist()
        focus = [1, 2, 2, 2]
        order += [int(sampler.choice(pools[focus[i % 4]])) for i in range(cfg["focused_draws"])]
        sampler.shuffle(order)
        values = []
        net.train()
        for off in range(0, len(order), 4):
            items = [patch(tr[i], True) for i in order[off : off + 4]]
            x = torch.from_numpy(np.stack([v[0] for v in items]))
            y = torch.from_numpy(np.stack([v[1] for v in items]))
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cpu", dtype=torch.bfloat16):
                raw, boundary = net.forward_with_boundary(x)
            value = loss(semantic_logits(raw.float()), y, weights, boundary.float(), x[:, 17])
            value.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5, error_if_nonfinite=True)
            optimizer.step()
            values.append(float(value.detach()))
        net.eval()
        tp = fp = fn = 0
        with torch.inference_mode():
            for off in range(0, len(va), 4):
                items = [patch(r) for r in va[off : off + 4]]
                x = torch.from_numpy(np.stack([v[0] for v in items]))
                g = np.stack([v[1] for v in items])
                p = semantic_logits(net(x)).argmax(1).numpy() + 1
                v = (g == 1) | (g == 2)
                tp += int(((g == 2) & (p == 2) & v).sum())
                fp += int(((g == 1) & (p == 2) & v).sum())
                fn += int(((g == 2) & (p == 1) & v).sum())
        score = 2 * tp / max(1, 2 * tp + fp + fn)
        trace.append([epoch, float(np.mean(values)), score])
        schedule.step()
        checkpoint = dict(state_dict=net.state_dict())
        torch.save(checkpoint, output / "last.pt")
        if score > best:
            best = score
            torch.save(checkpoint, output / "best.pt")
        if curves:
            np.savez_compressed(
                curves,
                epoch=np.array(trace)[:, 0],
                training_loss=np.array(trace)[:, 1],
                validation_new_root_Dice=np.array(trace)[:, 2],
            )
    return best
