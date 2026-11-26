"""Joint graph training for root identity, junction continuation and temporal state."""

from pathlib import Path
import json
import numpy as np, torch
from torch.nn import functional as F
from .core.model import TRGDNetwork
from .core.backbone import pool_groups
from .core.heads import PairHead, matching_metrics
from ..common import ROOT, read_json


def train(dataset, groups, output, initial=None, epochs=100, threads=2, curves=None):
    """Optimize graph and pair heads using root, link and arm-assignment supervision."""
    cfg = read_json(ROOT / "configs/optimization.json")
    torch.set_num_threads(threads)
    torch.manual_seed(cfg["seed"])
    d = dict(np.load(dataset))
    groups = json.loads(Path(groups).read_text())
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    def t(key):
        """Use FP32 graph features while retaining integer indexing tensors."""
        value = torch.from_numpy(d[key])
        return value.float() if value.is_floating_point() else value
    model = TRGDNetwork()
    model.native_width = int(d["native_size"][0])
    model.native_height = int(d["native_size"][1])
    pair = PairHead(len(d["pair_mean"]))
    if initial:
        ck = torch.load(initial, map_location="cpu", weights_only=True)
        model.load_state_dict(ck["backbone"])
        pair.load_state_dict(ck["pair"])
    for module in [model.pixel, model.local, model.edit, model.branch]:
        for p in module.parameters():
            p.requires_grad_(False)
    optimizer = torch.optim.AdamW(
        [
            dict(
                params=[p for p in model.parameters() if p.requires_grad],
                lr=cfg["backbone_learning_rate"],
            ),
            dict(params=pair.parameters(), lr=cfg["pair_learning_rate"]),
        ],
        weight_decay=cfg["weight_decay"],
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, epochs, eta_min=cfg["minimum_learning_rate"]
    )
    frames = t("frames").float()
    x = t("x")
    edges = t("pairs")
    attrs = t("attrs")
    phase = t("phase")
    centers = t("centers")
    geometry = t("geometry")
    an = t("arm_nodes")
    ptr = t("arm_ptr")
    A = t("pair_a")
    B = t("pair_b")
    mu = t("pair_mean")
    sd = t("pair_std")
    fixed = t("pair_fixed")
    y = t("pair_target").float()
    tr = np.flatnonzero(d["pair_split"] == 0)
    va = np.flatnonzero(d["pair_split"] == 1)
    pos = torch.tensor(float((y[tr] == 0).sum() / (y[tr] == 1).sum()))
    idx = t("rank_idx")
    rmask = t("rank_mask")
    target = t("rank_target")
    rn = t("root_nodes")
    rp = t("root_ptr")
    rt = t("root_target").float()
    temporal = t("temporal_pairs")
    same = d["phase"][d["pairs"][:, 0]] == d["phase"][d["pairs"][:, 1]]
    linktarget = t("edge_target").float()
    best = -float("inf")
    trace = []

    def pair_features(z):
        e = F.normalize(pool_groups(z, an, ptr), dim=1)
        return (torch.cat([(e[A] - e[B]).abs(), e[A] * e[B], fixed], 1) - mu) / sd

    def forward():
        return model(frames, x, edges, attrs, phase, centers, geometry)

    for epoch in range(1, epochs + 1):
        model.train()
        pair.train()
        optimizer.zero_grad(set_to_none=True)
        h, links, z = forward()
        scores = pair(pair_features(z))
        bce = F.binary_cross_entropy_with_logits(scores[tr], y[tr], pos_weight=pos)
        rank = F.cross_entropy((scores[idx] * rmask).sum(-1), target)
        identity = []
        for relation in [True, False]:
            use = np.flatnonzero((d["edge_split"] == 0) & (same == relation))
            v = linktarget[use]
            pw = torch.tensor(float((v == 0).sum() / (v == 1).sum()))
            identity.append(F.binary_cross_entropy_with_logits(links[use], v, pos_weight=pw))
        state = model.root_state(pool_groups(h, rn, rp))[:, 0]
        rootloss = F.binary_cross_entropy_with_logits(state, rt)
        p = state.sigmoid()
        consistency = (
            F.relu(p[temporal[:, 1]] - p[temporal[:, 0]]).square().mean()
            if len(temporal)
            else state.sum() * 0
        )
        value = (
            bce
            + cfg["ranking_loss_weight"] * rank
            + cfg["identity_loss_weight"] * torch.stack(identity).mean()
            + cfg["root_state_loss_weight"] * rootloss
            + cfg["temporal_consistency_loss_weight"] * consistency
        )
        assert torch.isfinite(value)
        value.backward()
        torch.nn.utils.clip_grad_norm_(
            list(model.parameters()) + list(pair.parameters()), 5, error_if_nonfinite=True
        )
        optimizer.step()
        schedule.step()
        model.eval()
        pair.eval()
        with torch.inference_mode():
            hh, ll, zz = forward()
            pred = pair(pair_features(zz))
            vl = float(F.binary_cross_entropy_with_logits(pred[va], y[va]))
            m = matching_metrics(groups, pred.numpy(), d["pair_raw"], 1, 2.0)
        score = m["accuracy"] - 0.001 * vl
        checkpoint = dict(backbone=model.state_dict(), pair=pair.state_dict())
        trace.append([epoch, float(value.detach()), vl, m["accuracy"]])
        if score > best:
            best = score
            torch.save(checkpoint, output / "best.pt")
        torch.save(checkpoint, output / "last.pt")
        if curves:
            np.savez_compressed(
                curves,
                epoch=np.array(trace)[:, 0],
                training_loss=np.array(trace)[:, 1],
                validation_pair_loss=np.array(trace)[:, 2],
                validation_assignment_accuracy=np.array(trace)[:, 3],
            )
    return best
