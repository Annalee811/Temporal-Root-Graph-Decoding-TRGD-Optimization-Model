"""Map known root identity supervision onto the current native foreground graph."""

from pathlib import Path
import json, pickle
import numpy as np
from scipy.spatial import cKDTree
from PIL import Image
from ..common import ROOT, sequence, write_json, sha256
from .graph import build
from .core.topology import matchings


def prepare(manifest, segmentation, classification, reference, output):
    """Build graph targets conservatively; unknown or conflicting root IDs are ignored."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    meta, frames = sequence(manifest)
    build(meta["position"], frames, Path(segmentation), Path(classification), output)
    path = output / "local/data/graph"
    g = dict(np.load(path / "graph.npz"))
    extra = np.load(path / "extra.npz")
    owners = dict(np.load(path / "ownership.npz"))
    ref = dict(np.load(reference))
    raw = np.load(output / "raw_graph.npz")["features"]
    top = pickle.loads((output / "joint/data/topology.pkl").read_bytes())
    n = len(g["x"])
    nr = max(int(ref[t + "_root_id"].max()) for t in owners) + 1
    hist = np.zeros((n, nr), np.int64)
    splits = np.zeros((n, 3), np.int64)
    total = np.zeros(n, np.int64)
    for t, owner in owners.items():
        valid = owner >= 0
        idx = owner[valid]
        total += np.bincount(idx, minlength=n)
        roots = ref[t + "_root_id"]
        take = valid & (roots >= 0)
        hist += np.bincount(owner[take] * nr + roots[take], minlength=n * nr).reshape(n, nr)
        sp = ref["spatial_split"]
        take = valid & (sp >= 0)
        splits += np.bincount(owner[take] * 3 + sp[take], minlength=n * 3).reshape(n, 3)
    coverage = hist.sum(1) / total.clip(1)
    purity = hist.max(1) / hist.sum(1).clip(1)
    node_id = hist.argmax(1).astype(np.int32)
    node_id[(coverage < 0.60) | (purity < 0.95)] = -1
    node_split = splits.argmax(1).astype(np.int8)
    node_split[splits.max(1) / total.clip(1) < 0.95] = -1
    a, b = g["pairs"].T
    valid = (
        (node_id[a] >= 0)
        & (node_id[b] >= 0)
        & (node_split[a] >= 0)
        & (node_split[a] == node_split[b])
    )
    edge_target = np.full(len(a), -1, np.int8)
    edge_target[valid] = node_id[a[valid]] == node_id[b[valid]]
    edge_split = np.where(valid, node_split[a], -1).astype(np.int8)
    trees = {}
    direction = {}
    rgb = {}
    for f in frames:
        t = f["period"]
        rgb[t] = np.array(Image.open(f["path"])).astype(np.float32) / 255
        points = []
        vectors = []
        for seg in top["topos"][t]["segments"]:
            q = seg["points"]
            v = (
                q[np.minimum(np.arange(len(q)) + 5, len(q) - 1)]
                - q[np.maximum(np.arange(len(q)) - 5, 0)]
            )
            v = v / np.linalg.norm(v, axis=1).clip(1e-8)[:, None]
            points.extend(q)
            vectors.extend(v)
        trees[t] = cKDTree(np.array(points))
        direction[t] = np.array(vectors)
    groups = []
    arm_nodes = []
    arm_ptr = [0]
    pair_a = []
    pair_b = []
    fixed = []
    target = []
    pair_split = []
    for f in frames:
        t = f["period"]
        tp = top["topos"][t]
        own = owners[t]
        roots = ref[t + "_root_id"]
        sp = ref["spatial_split"]
        for hub_id, hub in enumerate(tp["hubs"]):
            arms = hub["arms"]
            options = matchings(len(arms))
            if not options or any(len(arm["body_points"]) < 4 for arm in arms):
                continue
            arm_ids = []
            ids = []
            info = []
            partitions = []
            for arm in arms:
                q = arm["body_points"]
                nodes = np.unique(own[q[:, 1], q[:, 0]])
                nodes = nodes[nodes >= 0]
                ids.append(len(arm_ptr) - 1)
                arm_nodes.extend(nodes)
                arm_ptr.append(len(arm_nodes))
                rr = roots[q[:, 1], q[:, 0]]
                vals, cnt = np.unique(rr[rr >= 0], return_counts=True)
                rid = (
                    int(vals[cnt.argmax()])
                    if len(vals)
                    and cnt.max() / len(q) >= 0.6
                    and cnt.max() / len(rr[rr >= 0]) >= 0.95
                    else -1
                )
                arm_ids.append(rid)
                pp = sp[q[:, 1], q[:, 0]]
                vv, cc = np.unique(pp[pp >= 0], return_counts=True)
                partitions.append(
                    int(vv[cc.argmax()]) if len(vv) and cc.max() / len(q) >= 0.95 else -1
                )
                support = np.zeros(4, np.float32)
                for tt in owners:
                    dd, nn = trees[tt].query(q, k=4)
                    align = np.abs((direction[tt][nn] * arm["direction"]).sum(-1))
                    support[int(tt[1:]) - 1] = ((dd <= 3.5) & (align >= 0.9)).any(1).mean()
                info.append(
                    dict(
                        width=float(raw[nodes, 6].mean()),
                        color=rgb[t][q[:, 1], q[:, 0]].mean(0),
                        support=support,
                    )
                )
            part = partitions[0] if len(set(partitions)) == 1 and partitions[0] >= 0 else -1
            indices = {}
            for i in range(len(arms)):
                for j in range(i + 1, len(arms)):
                    u, v = info[i], info[j]
                    indices[f"{i},{j}"] = len(fixed)
                    fixed.append(
                        np.r_[
                            -arms[i]["direction"] @ arms[j]["direction"],
                            np.linalg.norm(arms[i]["point"] - arms[j]["point"]) / 16,
                            abs(u["width"] - v["width"]),
                            np.abs(u["color"] - v["color"]),
                            u["support"] + v["support"],
                            np.abs(u["support"] - v["support"]),
                            np.eye(4)[int(t[1:]) - 1],
                        ]
                    )
                    known = part >= 0 and arm_ids[i] >= 0 and arm_ids[j] >= 0
                    target.append(int(arm_ids[i] == arm_ids[j]) if known else -1)
                    pair_split.append(part if known else -1)
                    pair_a.append(ids[i])
                    pair_b.append(ids[j])
            correct = [
                k
                for k, opt in enumerate(options)
                if all(
                    arm_ids[i] >= 0 and arm_ids[j] >= 0 and arm_ids[i] == arm_ids[j] for i, j in opt
                )
            ]
            truth = (
                correct[0]
                if len(correct) == 1 and all(v >= 0 for v in arm_ids) and part >= 0
                else -1
            )
            groups.append(
                dict(
                    period=t,
                    hub=hub_id,
                    split=part,
                    target_option=truth,
                    pair_indices=indices,
                    options=options,
                )
            )
    state_lookup = {(int(t), int(r)): int(s) for t, r, s in ref["root_state_keys"]}
    nodes = []
    ptr = [0]
    state = []
    root_keys = []
    for phase in np.unique(g["phase"]):
        for rid in np.unique(node_id[(node_split == 0) & (g["phase"] == phase) & (node_id >= 0)]):
            selected = np.flatnonzero((node_split == 0) & (g["phase"] == phase) & (node_id == rid))
            if len(selected) < 2 or (int(phase), int(rid)) not in state_lookup:
                continue
            nodes.extend(selected)
            ptr.append(len(nodes))
            state.append(state_lookup[int(phase), int(rid)])
            root_keys.append((int(phase), int(rid)))
    previous = {k: i for i, k in enumerate(root_keys)}
    temporal = []
    for i, (phase, rid) in enumerate(root_keys):
        if (phase - 1, rid) in previous and state[i] == 0:
            temporal.append([previous[phase - 1, rid], i])
    norms = np.load(ROOT / "weights/pair_normalization.npz")
    data = dict(
        **g,
        geometry=extra["geometry"],
        frames=np.load(path / "frames.npz")["frames"],
        node_root_id=node_id,
        node_split=node_split,
        node_reference_coverage=coverage.astype(np.float32),
        edge_target=edge_target,
        edge_split=edge_split,
        arm_nodes=np.array(arm_nodes, np.int64),
        arm_ptr=np.array(arm_ptr, np.int64),
        pair_a=np.array(pair_a, np.int64),
        pair_b=np.array(pair_b, np.int64),
        pair_fixed=np.array(fixed, np.float32),
        pair_target=np.array(target, np.int8),
        pair_split=np.array(pair_split, np.int8),
        pair_mean=norms["mean"],
        pair_std=norms["std"],
        root_nodes=np.array(nodes, np.int64),
        root_ptr=np.array(ptr, np.int64),
        root_target=np.array(state, np.float32),
        temporal_pairs=np.array(temporal, np.int64).reshape(-1, 2),
        native_size=np.array(next(iter(rgb.values())).shape[:2][::-1], np.int32),
    )
    np.savez_compressed(output / "ownership_graph.npz", **data)
    write_json(output / "ownership_groups.json", groups)
    write_json(
        output / "ownership_preparation.json",
        dict(
            reference_sha256=sha256(reference),
            manifest_sha256=sha256(manifest),
            node_count=n,
            known_nodes=int((node_id >= 0).sum()),
            root_ids=int(len(np.unique(node_id[node_id >= 0]))),
            edge_counts={str(k): int((edge_split == k).sum()) for k in [0, 1, 2]},
            pair_counts={str(k): int((data["pair_split"] == k).sum()) for k in [0, 1, 2]},
            junction_counts={
                str(k): sum(q["split"] == k and q["target_option"] >= 0 for q in groups)
                for k in [0, 1, 2]
            },
            state_groups=len(state),
            state_supervision_split="train only",
            unknown_target=-1,
            mapping="Known source ownership overlap only; no nearest-root extrapolation onto unannotated pixels.",
        ),
    )
    return output / "ownership_graph.npz"
