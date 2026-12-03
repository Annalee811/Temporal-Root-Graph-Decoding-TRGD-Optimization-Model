"""Render reference-owned root IDs and measured TRGD learning diagnostics."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import average_precision_score, precision_recall_curve

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rootgraph.figures import style
from rootgraph.optimization.ownership_figures import save
from rootgraph.optimization.ownership_display import trace_and_tags, draw_tags
import matplotlib.pyplot as plt


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def export_scores(graph, inference, output):
    """Export validation edges after verifying inference graph ordering exactly."""
    graph, inference = Path(graph), Path(inference)
    g = np.load(graph)
    cached_graph = np.load(inference.parent.parent / "local/data/graph/graph.npz")
    for key in ["pairs", "attrs", "phase", "x", "centers"]:
        if not np.array_equal(g[key], cached_graph[key]):
            raise ValueError(f"Inference graph mismatch: {key}")
    cache = np.load(inference)
    pairs, attrs = g["pairs"], g["attrs"]
    connection = cache["connection"]
    assert connection.shape == (len(pairs),)
    known = (g["edge_split"] == 1) & (g["edge_target"] >= 0)
    geometry = np.exp(-((attrs[:, 0] * 32) ** 2) / 800) * attrs[:, 3] ** 2
    np.savez_compressed(
        output,
        target=g["edge_target"][known],
        within_period=(g["phase"][pairs[:, 0]] == g["phase"][pairs[:, 1]])[known],
        geometry=geometry[known],
        connection=connection[known],
        edge_index=np.flatnonzero(known),
    )
    metadata = {
        "checkpoint": "weights/trgd_optimizer.pt",
        "checkpoint_sha256": digest(ROOT / "weights/trgd_optimizer.pt"),
        "graph_sha256": digest(graph),
        "inference_sha256": digest(inference),
        "reference_sha256": digest(ROOT / "data/graph/root_ownership_reference.npz"),
        "split": 1,
        "score": "connection_probability * exp(-(32 * distance_feature)^2 / 800) * orientation_feature^2",
        "scope": "Labeled validation edges in a shared development graph; not independent root-instance or trajectory testing.",
    }
    Path(output).with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")


def display_match(truth, prediction):
    """One-to-one display mapping; retain unmatched clusters and missing predictions."""
    support = truth >= 0
    refs = np.unique(truth[support])
    preds = np.unique(prediction[support & (prediction >= 0)])
    if not len(preds):
        return {}, []
    overlap = np.zeros((len(refs), len(preds)), dtype=np.int64)
    valid = support & (prediction >= 0)
    np.add.at(
        overlap, (np.searchsorted(refs, truth[valid]), np.searchsorted(preds, prediction[valid])), 1
    )
    nr = np.array([(truth[support] == r).sum() for r in refs])
    npred = np.array([(prediction[support] == p).sum() for p in preds])
    iou = overlap / np.maximum(nr[:, None] + npred[None, :] - overlap, 1)
    rows, cols = linear_sum_assignment(-iou)
    mapping, records = {}, []
    for r, p in zip(rows, cols):
        if overlap[r, p]:
            mapping[int(preds[p])] = int(refs[r])
            records.append(
                dict(
                    predicted_local_id=int(preds[p]),
                    reference_id=int(refs[r]),
                    intersection_px=int(overlap[r, p]),
                    display_IoU=float(iou[r, p]),
                )
            )
    assert len(set(mapping.values())) == len(mapping)
    return mapping, records


def render(output, score_file, predictions):
    style()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((ROOT / "configs/supervision_visualization.json").read_text())
    ref = np.load(ROOT / "data/graph/root_ownership_reference.npz")
    x0, y0, x1, y1 = cfg["roi"]
    box = np.s_[y0:y1, x0:x1]
    fig = plt.figure(figsize=(12, 12), facecolor="white")
    fig.text(0.022, 0.972, "A", weight="bold", size=20)
    fig.text(
        0.54, 0.972, "Root-ID supervision and TRGD ownership", ha="center", weight="bold", size=17
    )
    records, coverage = [], []
    left, width, gap = 0.13, 0.207, 0.014
    height = width * (y1 - y0) / (x1 - x0)
    row_top, row_step = 0.928, 0.23
    for col, t in enumerate(cfg["periods"]):
        rgb = np.array(Image.open(ROOT / "data/sequence/images" / f"{t}.png"))[box].copy()
        truth = ref[t + "_root_id"][box]
        prediction = np.load(predictions / f"{t}_root_ids.npz")["root_id"][box]
        mapping, matches = display_match(truth, prediction)
        records.extend(dict(period=t, **m) for m in matches)
        support = truth >= 0
        unmatched = support & (prediction >= 0) & ~np.isin(prediction, list(mapping))
        missing = support & (prediction < 0)
        coverage.append(
            dict(
                period=t,
                reference_owned_px=int(support.sum()),
                unmatched_px=int(unmatched.sum()),
                missing_px=int(missing.sum()),
            )
        )
        for row in range(2):
            ax = fig.add_axes(
                [left + col * (width + gap), row_top - height - row * row_step, width, height]
            )
            tile, tags = trace_and_tags(
                rgb,
                truth,
                None if row == 0 else prediction,
                matching=mapping,
                limit=cfg["root_id_labels_per_tile"],
            )
            ax.imshow(tile, interpolation="none")
            ax.set_axis_off()
            if row == 0:
                ax.set_title(t, fontsize=16, pad=8)
            draw_tags(ax, tags, truth.shape, reserve_scale=row == 0 and col == 0)
            if row == 0 and col == 0:
                ax.plot([18, 118], [y1 - y0 - 25, y1 - y0 - 25], color="white", lw=2.5)
                ax.text(
                    68,
                    y1 - y0 - 40,
                    "100 px",
                    ha="center",
                    size=11,
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.6),
                )
    fig.text(
        0.068,
        row_top - height / 2,
        "Human root-ID\nreference",
        ha="center",
        va="center",
        size=14,
        weight="bold",
    )
    fig.text(
        0.068,
        row_top - height / 2 - row_step,
        "TRGD\n(latest)",
        ha="center",
        va="center",
        size=14,
        weight="bold",
    )
    fig.text(
        0.54,
        0.475,
        "White: root traces; R#: reference-aligned ID; P#: unmatched fragment ID.",
        ha="center",
        size=12,
    )
    fig.text(
        0.54,
        0.414,
        "Selected ID tags; missing predictions remain untraced within reference support.",
        ha="center",
        size=12,
    )

    fig.text(0.025, 0.371, "B", size=20, weight="bold")
    ax = fig.add_axes([0.105, 0.095, 0.365, 0.255])
    trace = np.load(ROOT / "data/graph/trgd_supervised_training_curves.npz")
    curves = dict(zip(trace["columns"], trace["values"].T))
    ax.plot(
        curves["epoch"],
        curves["training_total"],
        color="black",
        label="Total training objective",
        lw=1.7,
    )
    ax.plot(
        curves["epoch"],
        curves["training_continuation_BCE"],
        color="#777777",
        ls="--",
        label="Same-root training BCE",
        lw=1.7,
    )
    selected = int(trace["selected_epoch"])
    ax.axvline(selected, color="#777777", ls=":", lw=1)
    ax.text(
        selected - 2,
        ax.get_ylim()[1] * 0.97,
        f"Selected: {selected}",
        ha="right",
        va="top",
        size=12,
    )
    ax.set(
        xlabel="Epoch", ylabel="Training loss", xlim=(1, 100), title="Supervised neural learning"
    )
    ax.legend(loc="upper right", bbox_to_anchor=(1, 0.82), fontsize=11, frameon=False)
    ax.grid(alpha=0.14)

    fig.text(0.525, 0.371, "C", size=20, weight="bold")
    ax = fig.add_axes([0.605, 0.095, 0.365, 0.255])
    scores = np.load(score_file)
    summary = []
    for same, label, color in [
        (True, "Within period", "black"),
        (False, "Across periods", "#777777"),
    ]:
        use = scores["within_period"] == same
        y = scores["target"][use]
        for learned, suffix in [(True, "TRGD"), (False, "geometry")]:
            score = scores["geometry"][use] * (scores["connection"][use] if learned else 1)
            precision, recall, _ = precision_recall_curve(y, score)
            ap = average_precision_score(y, score)
            ax.plot(
                recall,
                precision,
                color=color,
                ls="-" if learned else "--",
                lw=1.6,
                label=f"{label}, {suffix}: {ap:.3f}",
            )
            summary.append(
                dict(
                    relation=label, score=suffix, n=int(len(y)), positive=int(y.sum()), AP=float(ap)
                )
            )
    ax.set(
        xlabel="Recall",
        ylabel="Precision",
        xlim=(0, 1.01),
        ylim=(0, 1.02),
        title="Validation same-root discrimination",
    )
    ax.legend(
        loc="lower left",
        fontsize=10.5,
        frameon=False,
        title="Average precision (AP)",
        title_fontsize=11,
    )
    ax.grid(alpha=0.14)
    fig.text(
        0.54,
        0.032,
        "Shared development graph; relation-level validation, not independent root tracking.",
        ha="center",
        size=12,
    )
    save(fig, output, "TRGD_root_ID_supervision")
    for name, rows in [
        ("display_ID_matching.csv", records),
        ("display_support.csv", coverage),
        ("validation_relation_metrics.csv", summary),
    ]:
        with (output / name).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    (output / "figure_metadata.json").write_text(
        json.dumps(
            dict(
                config=cfg,
                validation=summary,
                reference_sha256=digest(ROOT / "data/graph/root_ownership_reference.npz"),
                score_sha256=digest(score_file),
                training_trace_sha256=digest(
                    ROOT / "data/graph/trgd_supervised_training_curves.npz"
                ),
                predicted_root_id_sha256={
                    t: digest(predictions / f"{t}_root_ids.npz") for t in cfg["periods"]
                },
            ),
            indent=2,
        )
        + "\n"
    )
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "figures/root_id_supervision")
    parser.add_argument(
        "--scores", type=Path, default=ROOT / "data/graph/root_identity_validation_scores.npz"
    )
    parser.add_argument("--predictions", type=Path, default=ROOT / "results/continuity/predictions")
    parser.add_argument(
        "--graph", type=Path, help="Prepared ownership_graph.npz for score re-extraction."
    )
    parser.add_argument(
        "--inference", type=Path, help="Matching joint/joint_inference.npz from TRGD inference."
    )
    args = parser.parse_args()
    if bool(args.graph) != bool(args.inference):
        parser.error("--graph and --inference must be supplied together")
    if args.graph:
        export_scores(args.graph, args.inference, args.scores)
    render(args.output, args.scores, args.predictions)


if __name__ == "__main__":
    main()
