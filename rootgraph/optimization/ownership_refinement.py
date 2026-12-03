"""Associate decoded root-axis fragments using learned root identity and endpoint constraints.

The semantic decoder is frozen. This stage changes root-instance ownership only;
RGB, root foreground and new/existing-root labels remain byte-for-byte unchanged.
"""

from pathlib import Path
import json, pickle
import numpy as np
import torch
from torch.nn import functional as F
from scipy.spatial import cKDTree
from ..common import write_json, sha256
from .core.model import TRGDNetwork


def score_candidates(
    work,
    checkpoint,
    max_distance=20,
    min_alignment=0.9,
    min_facing=0.8,
    min_axis_samples=8,
    use_inference_cache=False,
):
    """Generate admissible free-endpoint links without reading reference root IDs."""
    work = Path(work)
    ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
    d = dict(np.load(work / "local/data/graph/graph.npz"))
    extra = np.load(work / "local/data/graph/extra.npz")["geometry"]
    frames = np.load(work / "local/data/graph/frames.npz")["frames"].astype(np.float32)
    meta = json.loads((work / "graph_metadata.json").read_text())
    model = TRGDNetwork()
    model.load_state_dict(ck.get("ownership_backbone", ck["backbone"]))
    options = ck.get("ownership_model_options", ck.get("model_options", {}))
    model.relax_native_edges = options.get("relax_native_edges", False)
    model.native_width = meta["native_width"]
    model.native_height = meta["native_height"]
    model.eval()
    torch.set_num_threads(2)
    with torch.inference_mode():
        if use_inference_cache:
            if "ownership_backbone" in ck or sha256(checkpoint) != sha256(
                work / "joint/joint_best.pt"
            ):
                raise ValueError("Cached graph features must match the bound neural checkpoint.")
            h = torch.from_numpy(np.load(work / "joint/joint_inference.npz")["h"])
        else:
            h, _, _ = model(
                torch.from_numpy(frames),
                *[torch.from_numpy(d[k]) for k in ["x", "pairs", "attrs", "phase", "centers"]],
                torch.from_numpy(extra),
            )
        identity = model.identity(h).numpy()
    owners = dict(np.load(work / "local/data/graph/ownership.npz"))
    raw = np.load(work / "raw_graph.npz")["features"]
    snaps = pickle.loads((work / "axis/root_axis_snapshots.pkl").read_bytes())
    candidates = []
    for t, snapshot in snaps.items():
        points = snapshot["points"]
        endpoints = []
        for axis, p in enumerate(points):
            if len(p) < min_axis_samples:
                continue
            for end in [0, 1]:
                q = p if end == 0 else p[::-1]
                p0 = q[0].astype(float)
                direction = p0 - q[min(7, len(q) - 1)]
                norm = np.linalg.norm(direction)
                if norm < 2:
                    continue
                if (
                    p0[0] < 2
                    or p0[1] < 2
                    or p0[0] > meta["native_width"] - 3
                    or p0[1] > meta["native_height"] - 3
                ):
                    continue
                body = q[2 : min(18, len(q))]
                node = np.unique(owners[t][body[:, 1], body[:, 0]])
                node = node[node >= 0]
                if not len(node):
                    continue
                endpoints.append(
                    dict(
                        axis=axis,
                        end=end,
                        xy=p0,
                        direction=direction / norm,
                        identity=identity[node].mean(0),
                        width=float(raw[node, 6].mean()),
                    )
                )
        if not endpoints:
            continue
        xy = np.array([v["xy"] for v in endpoints])
        tree = cKDTree(xy)
        feats = []
        items = []
        for i, j in sorted(tree.query_pairs(max_distance)):
            a, b = endpoints[i], endpoints[j]
            if a["axis"] == b["axis"]:
                continue
            delta = b["xy"] - a["xy"]
            dist = np.linalg.norm(delta)
            if dist < 0.5:
                continue
            unit = delta / dist
            facing = min(float(a["direction"] @ unit), float(-b["direction"] @ unit))
            alignment = float(-a["direction"] @ b["direction"])
            if facing < min_facing or alignment < min_alignment:
                continue
            attr = np.r_[
                dist / 32,
                np.abs(delta) / 32,
                alignment,
                0,
                0,
                abs(a["width"] - b["width"]),
                dist / 100,
            ]
            feats.append(
                np.r_[np.abs(a["identity"] - b["identity"]), a["identity"] * b["identity"], attr]
            )
            items.append(
                dict(
                    period=t,
                    axis_a=a["axis"],
                    axis_b=b["axis"],
                    end_a=a["end"],
                    end_b=b["end"],
                    distance_px=float(dist),
                    facing=facing,
                    alignment=alignment,
                    point_a=a["xy"].tolist(),
                    point_b=b["xy"].tolist(),
                )
            )
        if feats:
            with torch.inference_mode():
                value = (
                    model.connection(torch.tensor(np.array(feats), dtype=torch.float32))[:, 0]
                    .sigmoid()
                    .numpy()
                )
            for item, p in zip(items, value):
                item["same_root_probability"] = float(p)
                candidates.append(item)
    return candidates


def apply_links(work, candidates, threshold=0.9, max_distance=20):
    """Join compatible ownership IDs while preserving all semantic label pixels."""
    work = Path(work)
    snaps = pickle.loads((work / "axis/root_axis_snapshots.pkl").read_bytes())
    accepted = []
    groups = {}
    for t, snapshot in snaps.items():
        owner_path = work / "junction/ownership" / (t + "_axis_owner.npz")
        owner = np.load(owner_path)["axis"]
        parent = np.arange(len(snapshot["points"]))
        used = set()

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = int(parent[a])
            return a

        eligible = [
            v
            for v in candidates
            if v["period"] == t
            and v["same_root_probability"] >= threshold
            and v["distance_px"] <= max_distance
        ]
        for v in sorted(
            eligible,
            key=lambda v: -(
                v["same_root_probability"] * v["alignment"] * np.exp(-v["distance_px"] / 20)
            ),
        ):
            a, b = v["axis_a"], v["axis_b"]
            ea, eb = (a, v["end_a"]), (b, v["end_b"])
            ra, rb = find(a), find(b)
            if ra == rb or ea in used or eb in used:
                continue
            parent[rb] = ra
            used.update([ea, eb])
            accepted.append(v)
        mapping = np.array([find(i) for i in range(len(parent))])
        known = owner >= 0
        owner[known] = mapping[owner[known]]
        np.savez_compressed(owner_path, axis=owner)
        groups[t] = {str(int(k)): np.flatnonzero(mapping == k).tolist() for k in np.unique(mapping)}
    write_json(
        work / "ownership_association.json",
        dict(
            threshold=threshold,
            max_distance_px=max_distance,
            candidates=len(candidates),
            accepted=accepted,
            groups=groups,
            semantic_pixels_changed=0,
            foreground_pixels_changed=0,
        ),
    )
    return accepted


def refine(work, checkpoint, config):
    candidates = score_candidates(work, checkpoint)
    write_json(Path(work) / "ownership_candidates.json", candidates)
    return apply_links(
        work,
        candidates,
        config.get("fragment_identity_threshold", 0.9),
        config.get("fragment_max_distance", 20),
    )
