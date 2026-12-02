"""Evaluate supplied graph weights and render structural-association publication figures.

All comparisons share the same candidate graph. Split 2 is a label holdout within
that graph, not an independent minirhizotron or a node-disjoint benchmark.
"""

from pathlib import Path
import argparse
import csv
import json
import os
import sys
from decimal import Decimal, ROUND_HALF_UP

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(ROOT / ".cache"))

import numpy as np
from PIL import Image
from scipy.stats import binomtest
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
import torch
from torch.nn import functional as F
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from rootgraph.common import sha256, write_csv, write_json
from rootgraph.figures import style
from rootgraph.optimization.core.model import TRGDNetwork
from rootgraph.optimization.core.backbone import pool_groups
from rootgraph.optimization.core.heads import PairHead, group_score

NAMES = ["Geometry only", "Initialization", "TRGD"]
COLORS = ["#777777", "#CB8B2F", "#2166AC"]
LINESTYLES = ["--", ":", "-"]


def infer(data, output):
    """Run initial and selected graph/continuation checkpoints without training."""
    torch.set_num_threads(4)
    result = {}

    def tensor(key):
        value = torch.from_numpy(data[key])
        return value.float() if value.is_floating_point() else value

    for label, filename in [
        ("initial", "optimization_initial.pt"),
        ("trained", "trgd_optimizer.pt"),
    ]:
        checkpoint = torch.load(ROOT / "weights" / filename, map_location="cpu", weights_only=True)
        network = TRGDNetwork()
        network.load_state_dict(checkpoint["backbone"])
        network.native_width, network.native_height = map(int, data["native_size"])
        network.eval()
        head = PairHead(len(data["pair_mean"]))
        head.load_state_dict(checkpoint["pair"])
        head.eval()
        with torch.inference_mode():
            _, connection, embedding = network(
                *[
                    tensor(k)
                    for k in ["frames", "x", "pairs", "attrs", "phase", "centers", "geometry"]
                ]
            )
            arm = F.normalize(pool_groups(embedding, tensor("arm_nodes"), tensor("arm_ptr")), dim=1)
            a, b = tensor("pair_a"), tensor("pair_b")
            feature = torch.cat([(arm[a] - arm[b]).abs(), arm[a] * arm[b], tensor("pair_fixed")], 1)
            feature = (feature - tensor("pair_mean")) / tensor("pair_std")
            result[label + "_pair"] = head(feature).numpy()
            result[label + "_edge"] = connection.sigmoid().numpy()
    np.savez_compressed(output / "scores.npz", **result)
    return result


def evaluate(data, groups, scores, split):
    """Score all labeled pairs/temporal edges and all complete junction assignments."""
    geometry = data["pair_raw"][:, 96]
    pair_scores = [
        2 * geometry,
        scores["initial_pair"] + 2 * geometry,
        scores["trained_pair"] + 2 * geometry,
    ]
    a, b = data["pairs"].T
    temporal = data["phase"][a] != data["phase"][b]
    proximity = np.exp(-((32 * data["attrs"][:, 0]) ** 2) / 800) * data["attrs"][:, 3] ** 2
    edge_scores = [
        proximity,
        scores["initial_edge"] * proximity,
        scores["trained_edge"] * proximity,
    ]
    selections = [
        (data["pair_split"] == split) & np.isin(data["pair_target"], [0, 1]),
        (data["edge_split"] == split) & temporal & np.isin(data["edge_target"], [0, 1]),
    ]
    arrays = [data["pair_target"], data["edge_target"]]
    records, curves = [], {}
    for task, select, target, variants in zip(
        ["Root-arm continuation", "Temporal identity association"],
        selections,
        arrays,
        [pair_scores, edge_scores],
    ):
        y = target[select]
        assert len(y) and set(np.unique(y)) == {0, 1}
        for name, score in zip(NAMES, variants):
            p, r, thresholds = precision_recall_curve(y, score[select])
            curves[task, name] = (p, r, thresholds)
            records.append(
                dict(
                    task=task,
                    model=name,
                    split=split,
                    n=len(y),
                    positive=int(y.sum()),
                    AP=float(average_precision_score(y, score[select])),
                    ROC_AUC=float(roc_auc_score(y, score[select])),
                )
            )
    assignments = []
    for i, group in enumerate(groups):
        if group["split"] != split or group["target_option"] < 0:
            continue
        predictions = []
        for logits in [np.zeros_like(geometry), scores["initial_pair"], scores["trained_pair"]]:
            predictions.append(int(group_score(group, logits, data["pair_raw"], 2).argmax()))
        assignments.append(
            dict(
                group_index=i,
                reference=int(group["target_option"]),
                geometry=predictions[0],
                initialization=predictions[1],
                trgd=predictions[2],
            )
        )
    y = np.array([v["reference"] for v in assignments])
    correct = (
        np.array([[v[k] for v in assignments] for k in ["geometry", "initialization", "trgd"]]) == y
    )
    gain = int((~correct[0] & correct[2]).sum())
    loss = int((correct[0] & ~correct[2]).sum())
    rng = np.random.default_rng(20261202)
    delta = correct[2].astype(float) - correct[0].astype(float)
    boot = delta[rng.integers(0, len(y), (5000, len(y)))].mean(1)
    summary = dict(
        split=split,
        junctions=len(y),
        correct=correct.sum(1).tolist(),
        accuracy=correct.mean(1).tolist(),
        coverage=[1.0, 1.0, 1.0],
        geometry_wrong_trgd_correct=gain,
        geometry_correct_trgd_wrong=loss,
        both_correct=int((correct[0] & correct[2]).sum()),
        both_wrong=int((~correct[0] & ~correct[2]).sum()),
        difference_percentage_points=float(delta.mean() * 100),
        paired_junction_bootstrap_95_percentile_pp=(
            100 * np.quantile(boot, [0.025, 0.975])
        ).tolist(),
        exact_mcnemar_p=float(binomtest(gain, gain + loss).pvalue) if gain + loss else 1.0,
    )
    return records, curves, assignments, summary


def path_label(option):
    return " + ".join("–".join(str(i + 1) for i in pair) for pair in option)


def draw_case(ax, image, example, group, option, original=False):
    """Overlay candidate centerlines and a local arm-pair decision on unmodified RGB."""
    x0, y0, x1, y1 = example["roi"]
    ax.imshow(image[y0:y1, x0:x1], interpolation="none")
    if not original:
        palette = ["#22B8A5", "#C98EDC", "#F3C55A", "#72B7E6"]
        colors = {i: "#BDBDBD" for i in range(len(example["arm_paths"]))}
        for k, pair in enumerate(group["options"][option]):
            for arm in pair:
                colors[arm] = palette[k]
        for i, coords in enumerate(example["arm_paths"]):
            points = np.array(coords)
            ax.plot(
                points[:, 0] - x0,
                points[:, 1] - y0,
                color=colors[i],
                lw=2.0,
                solid_capstyle="round",
            )
        center = np.array(example["center"]) - [x0, y0]
        for k, (i, j) in enumerate(group["options"][option]):
            ends = [
                np.array(example["arm_paths"][i][0]) - [x0, y0],
                center,
                np.array(example["arm_paths"][j][0]) - [x0, y0],
            ]
            points = np.array(ends)
            ax.plot(points[:, 0], points[:, 1], color=palette[k], lw=2.0, solid_capstyle="round")
        for i, coords in enumerate(example["arm_paths"]):
            points = np.array(coords)
            q = points[min(22, len(points) - 1)] - [x0, y0]
            ax.text(
                q[0],
                q[1],
                str(i + 1),
                fontsize=14,
                ha="center",
                va="center",
                color="black",
                bbox=dict(
                    boxstyle="round,pad=0.08", facecolor="white", edgecolor="none", alpha=0.95
                ),
            )
        ax.text(
            0.5,
            -0.035,
            path_label(group["options"][option]),
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=14,
            color="black",
        )
    else:
        ax.text(
            0.04,
            0.96,
            example["period"],
            transform=ax.transAxes,
            va="top",
            color="black",
            fontsize=14,
            bbox=dict(facecolor="white", edgecolor="none", pad=2),
        )
        ax.add_patch(Rectangle((5, 100), 45, 21, facecolor="white", edgecolor="none", zorder=1))
        ax.plot([8, 40], [115, 115], color="black", lw=2.2, zorder=2)
        ax.text(24, 110, "32 px", color="black", ha="center", va="bottom", fontsize=14, zorder=3)
    ax.set(xlim=(0, x1 - x0 - 1), ylim=(y1 - y0 - 1, 0))
    ax.set_axis_off()


def make_main(data, groups, scores, records, curves, assignments, summary, output):
    """Compose two junction examples, continuation PR and temporal-association PR."""
    style()
    fig = plt.figure(figsize=(11.2, 11.1), facecolor="white")
    fig.text(0.035, 0.98, "A", fontsize=20, fontweight="bold", va="top")
    fig.text(
        0.09,
        0.976,
        "Root-arm continuation at held-out junctions",
        fontsize=16,
        fontweight="bold",
        va="top",
    )
    left, width, gap, top = 0.09, 0.211, 0.014, 0.907
    height = width * 11.2 / 11.1
    for j, title in enumerate(["RGB", "Reference pairing", "Geometry only", "TRGD pairing"]):
        fig.text(
            left + j * (width + gap) + width / 2,
            0.938,
            title,
            ha="center",
            fontsize=14,
            fontweight="bold",
        )
    examples = json.loads((ROOT / "data/graph/structural_examples.json").read_text())["cases"]
    decision = {r["group_index"]: r for r in assignments}
    for row, ex in enumerate(examples):
        i = ex["group_index"]
        assert i in decision
        g, q = groups[i], decision[i]
        image = np.array(
            Image.open(ROOT / "data/sequence/images" / (ex["period"] + ".png")).convert("RGB")
        )
        for col, option in enumerate([None, q["reference"], q["geometry"], q["trgd"]]):
            ax = fig.add_axes(
                [left + col * (width + gap), top - height - row * (height + 0.041), width, height]
            )
            draw_case(ax, image, ex, g, option, col == 0)
    for col, task, title, tag in [
        (0, "Root-arm continuation", "Root-arm continuation", "B"),
        (1, "Temporal identity association", "Cross-period identity association", "C"),
    ]:
        rect = [0.09 + col * 0.49, 0.095, 0.385, 0.275]
        ax = fig.add_axes(rect)
        fig.text(0.035 + col * 0.49, 0.39, tag, fontsize=20, fontweight="bold")
        fig.text(rect[0] + rect[2] / 2, 0.394, title, fontsize=15, fontweight="bold", ha="center")
        for name, color, ls in zip(NAMES, COLORS, LINESTYLES):
            p, r, _ = curves[task, name]
            info = next(v for v in records if v["task"] == task and v["model"] == name)
            ax.step(
                r,
                p,
                where="post",
                color=color,
                ls=ls,
                lw=1.8,
                label=f"{name} (AP = {info['AP']:.3f})",
            )
        info = next(v for v in records if v["task"] == task)
        prior = info["positive"] / info["n"]
        ax.axhline(prior, color="#AAAAAA", lw=0.9, ls=":")
        ax.set(xlim=(0, 1.01), ylim=(0, 1.04), xlabel="Recall", ylabel="Precision")
        ax.set_xticks(np.linspace(0, 1, 6))
        ax.set_yticks(np.linspace(0, 1, 6))
        ax.grid(alpha=0.13)
        ax.legend(
            loc="lower left",
            frameon=False,
            fontsize=14,
            handlelength=1.8,
            borderpad=0.2,
            labelspacing=0.35,
        )
        ax.text(
            0.03,
            0.38,
            f"n = {info['n']:,}; positives = {info['positive']:,}",
            transform=ax.transAxes,
            va="top",
            fontsize=14,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.8),
        )
    accuracy = summary["accuracy"]
    display = [
        str(Decimal(str(100 * value)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
        for value in accuracy
    ]
    fig.text(
        0.2825,
        0.026,
        "Complete pairing accuracy (%):\n"
        f"Geometry {display[0]} | Init. {display[1]} | TRGD {display[2]}",
        ha="center",
        va="center",
        fontsize=14,
    )
    fig.text(
        0.7725,
        0.026,
        "Within-graph label holdout (split 2)\nDevelopment analysis; shared graph context",
        ha="center",
        va="center",
        fontsize=14,
    )
    save_formats(fig, output, "TRGD_structural_learning")


def save_formats(fig, folder, name):
    """Write vector PDF/SVG and lossless high-resolution raster outputs."""
    fig.savefig(folder / (name + ".pdf"), dpi=600, facecolor="white")
    fig.savefig(folder / (name + ".svg"), dpi=600, facecolor="white")
    fig.savefig(folder / (name + ".png"), dpi=300, facecolor="white")
    fig.savefig(
        folder / (name + ".tiff"),
        dpi=600,
        facecolor="white",
        pil_kwargs={"compression": "tiff_lzw"},
    )
    plt.close(fig)


def axis_examples(snapshot_path, output):
    """Display actual decoded native-grid axes with period-local identifiers."""
    import pickle

    snapshots = pickle.load(Path(snapshot_path).open("rb"))
    style()
    fig = plt.figure(figsize=(12, 6.2))
    axes = np.empty((2, 4), dtype=object)
    width = 0.222
    height = width * 12 / 6.2 * 320 / 420
    for row in [0, 1]:
        for col in range(4):
            axes[row, col] = fig.add_axes(
                [0.075 + col * 0.228, 0.88 - height - row * (height + 0.022), width, height]
            )
    x0, y0, x1, y1 = (865, 650, 1285, 970)
    table = []
    palette = ["#22B8A5", "#C98EDC", "#F3C55A", "#72B7E6", "#ED8F77", "#AFDA78"]
    for col, t in enumerate(["T1", "T2", "T3", "T4"]):
        image = np.array(Image.open(ROOT / "data/sequence/images" / (t + ".png")))
        for row in [0, 1]:
            axes[row, col].imshow(image[y0:y1, x0:x1], interpolation="none")
            axes[row, col].set(xlim=(0, x1 - x0 - 1), ylim=(y1 - y0 - 1, 0))
            axes[row, col].set_axis_off()
        axes[0, col].set_title(t, fontsize=14, fontweight="bold")
        visible = []
        for i, p in enumerate(snapshots[t]["points"]):
            p = np.asarray(p)
            use = (p[:, 0] >= x0) & (p[:, 0] < x1) & (p[:, 1] >= y0) & (p[:, 1] < y1)
            if use.sum() < 12:
                continue
            visible.append((int(use.sum()), i, p, use))
        visible.sort(reverse=True, key=lambda z: z[0])
        label_positions = []
        for j, (n, i, p, use) in enumerate(visible):
            q = p.astype(float) - [x0, y0]
            q[~use] = np.nan
            axes[1, col].plot(q[:, 0], q[:, 1], color=palette[j % len(palette)], lw=1.3)
            table.append(
                dict(
                    period=t,
                    local_axis_id=i,
                    visible_skeleton_samples=n,
                    roi_x0=x0,
                    roi_y0=y0,
                    roi_x1=x1,
                    roi_y1=y1,
                )
            )
            if j < 3:
                v = p[use] - [x0, y0]
                valid = (
                    (v[:, 0] > 25)
                    & (v[:, 0] < x1 - x0 - 25)
                    & (v[:, 1] > 20)
                    & (v[:, 1] < y1 - y0 - 20)
                )
                pool = v[valid] if valid.any() else v
                candidates = pool[np.linspace(0, len(pool) - 1, min(15, len(pool))).astype(int)]
                if label_positions:
                    distance = np.linalg.norm(
                        candidates[:, None] - np.array(label_positions)[None], axis=2
                    ).min(1)
                    v = candidates[distance.argmax()]
                else:
                    v = pool[len(pool) // 2]
                label_positions.append(v)
                v = np.clip(v, [35, 20], [x1 - x0 - 35, y1 - y0 - 20])
                axes[1, col].text(
                    v[0],
                    v[1],
                    str(i),
                    fontsize=12,
                    color="black",
                    ha="center",
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.9),
                )
    axes[0, 0].add_patch(Rectangle((10, 278), 112, 32, facecolor="white", edgecolor="none"))
    axes[0, 0].plot([16, 116], [302, 302], color="black", lw=2)
    axes[0, 0].text(66, 296, "100 px", color="black", ha="center", fontsize=12)
    fig.text(0.015, 0.72, "RGB", rotation=90, fontsize=14, fontweight="bold", va="center")
    fig.text(0.015, 0.37, "Decoded axes", rotation=90, fontsize=14, fontweight="bold", va="center")
    fig.text(
        0.5,
        0.965,
        "Native-grid root-axis reconstruction across four periods",
        ha="center",
        fontsize=16,
        fontweight="bold",
    )
    fig.text(
        0.5,
        0.04,
        "Colors and IDs are local to each period; this view is qualitative, not a tracking-accuracy test.",
        ha="center",
        fontsize=12,
    )
    save_formats(fig, output, "TRGD_native_root_axes")
    write_csv(output / "native_axis_examples.csv", table)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/structural_evaluation")
    parser.add_argument(
        "--scores", type=Path, help="Previously generated graph scores; default reruns inference."
    )
    parser.add_argument(
        "--axis-cache", type=Path, help="Root-axis snapshots from the pipeline optimization cache."
    )
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    data = dict(np.load(ROOT / "data/graph/training_graph.npz"))
    groups = json.loads((ROOT / "data/graph/matching_groups.json").read_text())
    scores = dict(np.load(args.scores)) if args.scores else infer(data, out)
    records, curves, assignments, summary = evaluate(data, groups, scores, 2)
    write_csv(out / "structural_metrics.csv", records)
    write_csv(out / "junction_assignments.csv", assignments)
    curve_rows = []
    for (task, model), (p, r, thresholds) in curves.items():
        for j, (pp, rr) in enumerate(zip(p, r)):
            curve_rows.append(
                dict(
                    task=task,
                    model=model,
                    precision=float(pp),
                    recall=float(rr),
                    score_threshold=float(thresholds[j]) if j < len(thresholds) else "",
                )
            )
    write_csv(out / "precision_recall_curves.csv", curve_rows)
    report = dict(
        scope="Within-graph development label holdout; shared nodes and context; no independent minirhizotron or instance-tracking claim.",
        junction_assignment=summary,
        model_order=NAMES,
        root_arm_score="pair_logit + 2 * opposing_tangent_cosine",
        temporal_score="connection_probability * exp(-distance_px**2/800) * abs_tangent_cosine**2",
        segmentation_domain="Candidate graph supplied in data/graph/training_graph.npz; all variants use identical candidates.",
        reference_scope="Existing edge and junction labels; no complete root-instance or trajectory ground truth.",
        initial_checkpoint="A pretrained initialization, not a random or untrained network.",
        auxiliary_supervision="Root-state targets share the development graph and have no separately recorded held-out partition.",
        source_sha256={
            str(p.relative_to(ROOT)): sha256(p)
            for p in [
                ROOT / "data/graph/training_graph.npz",
                ROOT / "data/graph/matching_groups.json",
                ROOT / "weights/trgd_optimizer.pt",
                ROOT / "weights/optimization_initial.pt",
            ]
        },
        metrics=records,
    )
    write_json(out / "structural_evaluation.json", report)
    make_main(data, groups, scores, records, curves, assignments, summary, out)
    if args.axis_cache:
        axis_examples(args.axis_cache, out)
    print(json.dumps(dict(metrics=records, junction_assignment=summary), indent=2))


if __name__ == "__main__":
    main()
