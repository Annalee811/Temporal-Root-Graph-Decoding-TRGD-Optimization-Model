"""Root-identity supervised graph refinement with balanced contrastive and path losses."""

from pathlib import Path
import json, time
import numpy as np
import torch
from torch.nn import functional as F
from sklearn.metrics import average_precision_score
from ..common import ROOT, write_json, read_json
from .core.model import TRGDNetwork
from .core.heads import PairHead, matching_metrics
from .core.backbone import pool_groups


def supervised_contrastive(z, ids, temperature=0.15):
    """Pull equal root IDs together and discriminate different roots across periods."""
    logit = z @ z.T / temperature
    eye = torch.eye(len(z), dtype=torch.bool, device=z.device)
    positive = (ids[:, None] == ids[None, :]) & ~eye
    logit = logit.masked_fill(eye, -1e4)
    logp = logit - torch.logsumexp(logit, dim=1, keepdim=True)
    count = positive.sum(1)
    valid = count > 0
    return -(logp * positive).sum(1)[valid].div(count[valid]).mean() if valid.any() else z.sum() * 0


def train(dataset, groups_path, output, initial=None, epochs=100, config=None):
    """Use training labels only; select weights by validation association metrics."""
    cfg = read_json(config or ROOT / "configs/ownership_training.json")
    torch.set_num_threads(cfg["threads"])
    torch.manual_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    d = dict(np.load(dataset))
    groups = json.loads(Path(groups_path).read_text())
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)

    def t(k):
        v = torch.from_numpy(d[k])
        return v.float() if v.is_floating_point() else v.long()

    model = TRGDNetwork()
    model.native_width, model.native_height = map(int, d["native_size"])
    initial = Path(initial or ROOT / "weights/trgd_optimizer.pt")
    ck = torch.load(initial, weights_only=True, map_location="cpu")
    model.load_state_dict(ck["backbone"])
    head = PairHead(len(d["pair_mean"]))
    head.load_state_dict(ck["pair"])
    for module in [model.pixel, model.local, model.edit, model.branch]:
        for p in module.parameters():
            p.requires_grad_(False)
    args = [t(k) for k in ["frames", "x", "pairs", "attrs", "phase", "centers", "geometry"]]
    an, ptr = t("arm_nodes"), t("arm_ptr")
    A, B = t("pair_a"), t("pair_b")
    mu, sd = t("pair_mean"), t("pair_std")
    fixed = t("pair_fixed")

    def forward():
        return model(*args)

    def features(z):
        e = F.normalize(pool_groups(z, an, ptr), dim=1)
        return (torch.cat([(e[A] - e[B]).abs(), e[A] * e[B], fixed], 1) - mu) / sd

    model.eval()
    with torch.inference_mode():
        h0, _, _ = forward()
        teacher = model.root_state(h0)[:, 0].sigmoid().clone()
    model.relax_native_edges = cfg["relax_native_edges"]
    opt = torch.optim.AdamW(
        [
            dict(
                params=[p for p in model.parameters() if p.requires_grad],
                lr=cfg["backbone_learning_rate"],
            ),
            dict(params=head.parameters(), lr=cfg["pair_learning_rate"]),
        ],
        weight_decay=cfg["weight_decay"],
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, epochs, eta_min=cfg["minimum_learning_rate"]
    )
    rootids = d["node_root_id"]
    trainnodes = np.flatnonzero((d["node_split"] == 0) & (rootids >= 0))
    identity_groups = [
        np.flatnonzero((rootids == rid) & (d["node_split"] == 0))
        for rid in np.unique(rootids[trainnodes])
    ]
    pairtrain = np.flatnonzero(d["pair_split"] == 0)
    pairval = d["pair_split"] == 1
    y = t("pair_target").float()
    pos = torch.tensor(float((y[pairtrain] == 0).sum() / (y[pairtrain] == 1).sum()))
    same = d["phase"][d["pairs"][:, 0]] == d["phase"][d["pairs"][:, 1]]
    trainlinks = [
        np.flatnonzero((d["edge_split"] == 0) & (same == relation)) for relation in [True, False]
    ]
    edge_y = t("edge_target").float()
    temporal_val = (d["edge_split"] == 1) & ~same
    proximity = np.exp(-((d["attrs"][:, 0] * 32) ** 2) / 800) * d["attrs"][:, 3] ** 2
    idx = np.zeros(
        (sum(q["split"] == 0 and q["target_option"] >= 0 for q in groups), 3, 2), np.int64
    )
    mask = np.zeros(idx.shape, np.float32)
    rank_y = []
    counter = 0
    for q in groups:
        if q["split"] != 0 or q["target_option"] < 0:
            continue
        rank_y.append(q["target_option"])
        for j, op in enumerate(q["options"]):
            for k, (a, b) in enumerate(op):
                idx[counter, j, k] = q["pair_indices"][f"{a},{b}"]
                mask[counter, j, k] = 1
        counter += 1
    idx = torch.from_numpy(idx)
    mask = torch.from_numpy(mask)
    rank_y = torch.tensor(rank_y)
    rn, rp = t("root_nodes"), t("root_ptr")
    ry = t("root_target").float()
    temporal = t("temporal_pairs")
    train_node_tensor = torch.from_numpy(trainnodes)
    node_ids = t("node_root_id")
    path_keys = np.unique(rootids[trainnodes])
    path_index = torch.from_numpy(np.searchsorted(path_keys, rootids[trainnodes]))
    pair_geometry = cfg["geometry_weight"] * fixed[:, 0]
    best = -1.0
    trace = []
    start = time.monotonic()

    def snapshot():
        value = dict(
            backbone=model.state_dict(),
            pair=head.state_dict(),
            model_options={"relax_native_edges": cfg["relax_native_edges"]},
        )
        return value

    for epoch in range(1, epochs + 1):
        model.train()
        head.train()
        opt.zero_grad(set_to_none=True)
        h, links, z = forward()
        score = head(features(z))
        pv = F.binary_cross_entropy_with_logits(
            score[pairtrain], y[pairtrain], pos_weight=pos, reduction="none"
        )
        focal = (score[pairtrain].sigmoid() - y[pairtrain]).abs().detach().clamp_min(0.1)
        pairloss = (pv * (0.5 + focal)).mean()
        options = ((score[idx] + pair_geometry[idx]) * mask).sum(-1)
        correct = options.gather(1, rank_y[:, None])
        wrong = torch.ones_like(options, dtype=torch.bool).scatter_(1, rank_y[:, None], False)
        ranking = (
            F.cross_entropy(options, rank_y) + 0.25 * F.relu(1.0 + options - correct)[wrong].mean()
        )
        identity = []
        for use in trainlinks:
            v = edge_y[use]
            pw = torch.tensor(float((v == 0).sum() / (v == 1).sum()))
            loss = F.binary_cross_entropy_with_logits(
                links[use], v, pos_weight=pw, reduction="none"
            )
            hard = (v == 0) & (args[3][use, 0] < 0.5) & (args[3][use, 3] > 0.7)
            identity.append((loss * (1 + 2 * hard)).sum() / (1 + 2 * hard).sum())
        sampled = np.concatenate(
            [rng.choice(q, min(12, len(q)), replace=False) for q in identity_groups if len(q) >= 2]
        )
        if len(sampled) > 1200:
            sampled = rng.choice(sampled, 1200, replace=False)
        sampled = torch.from_numpy(sampled)
        contrast = supervised_contrastive(
            z[sampled], node_ids[sampled], cfg["contrastive_temperature"]
        )
        centroids = z.new_zeros((len(path_keys), z.shape[1])).index_add_(
            0, path_index, z[train_node_tensor]
        )
        count = torch.bincount(path_index, minlength=len(path_keys)).clamp_min(1)
        centroids = centroids / count[:, None]
        pathloss = (z[train_node_tensor] - centroids[path_index]).square().sum(1).mean()
        state = model.root_state(pool_groups(h, rn, rp))[:, 0]
        state_loss = F.binary_cross_entropy_with_logits(state, ry)
        p = state.sigmoid()
        time_loss = (
            F.relu(p[temporal[:, 1]] - p[temporal[:, 0]]).square().mean()
            if len(temporal)
            else p.sum() * 0
        )
        distill = F.binary_cross_entropy_with_logits(
            model.root_state(h[train_node_tensor])[:, 0], teacher[train_node_tensor]
        )
        value = (
            pairloss
            + cfg["ranking_weight"] * ranking
            + cfg["identity_weight"] * torch.stack(identity).mean()
            + cfg["contrastive_weight"] * contrast
            + cfg["path_weight"] * pathloss
            + cfg["state_weight"] * state_loss
            + cfg["chronology_weight"] * time_loss
            + cfg["distillation_weight"] * distill
        )
        assert torch.isfinite(value)
        value.backward()
        torch.nn.utils.clip_grad_norm_(
            list(model.parameters()) + list(head.parameters()), 5, error_if_nonfinite=True
        )
        opt.step()
        schedule.step()
        model.eval()
        head.eval()
        with torch.inference_mode():
            hh, ll, zz = forward()
            ss = head(features(zz)).numpy()
            edge = ll.sigmoid().numpy()
            acc = matching_metrics(
                groups, ss, np.c_[np.zeros((len(fixed), 96)), d["pair_fixed"]], 1, 2
            )["accuracy"]
            ap = float(
                average_precision_score(
                    d["pair_target"][pairval], (ss + pair_geometry.numpy())[pairval]
                )
            )
            temporal_ap = float(
                average_precision_score(
                    d["edge_target"][temporal_val], (edge * proximity)[temporal_val]
                )
            )
        quality = 0.5 * acc + 0.25 * ap + 0.25 * temporal_ap
        trace.append(
            [
                epoch,
                float(value.detach()),
                acc,
                ap,
                temporal_ap,
                float(contrast.detach()),
                float(pathloss.detach()),
            ]
        )
        if quality > best:
            best = quality
            torch.save(snapshot(), output / "best.pt")
            write_json(
                output / "selection.json",
                dict(
                    epoch=epoch,
                    validation_score=quality,
                    validation_junction_accuracy=acc,
                    validation_pair_AP=ap,
                    validation_temporal_AP=temporal_ap,
                ),
            )
        if epoch % 25 == 0:
            torch.save(snapshot(), output / f"epoch{epoch:03d}.pt")
        np.savez_compressed(
            output / "training_curves.npz",
            values=np.array(trace),
            columns=np.array(
                [
                    "epoch",
                    "training_loss",
                    "validation_junction_accuracy",
                    "validation_pair_AP",
                    "validation_temporal_AP",
                    "contrastive_loss",
                    "path_loss",
                ]
            ),
        )
        if epoch == 1 or epoch % 10 == 0:
            print(
                json.dumps(
                    dict(
                        epoch=epoch,
                        loss=float(value.detach()),
                        val_accuracy=acc,
                        val_pair_AP=ap,
                        val_temporal_AP=temporal_ap,
                        seconds=round(time.monotonic() - start, 1),
                    )
                ),
                flush=True,
            )
    return output / "best.pt"
