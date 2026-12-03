"""Compare selected reference and predicted root ownership on native RGB crops."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rootgraph.figures import style
from rootgraph.common import read_csv, write_json
from rootgraph.optimization.ownership_figures import save
from plot_latest_trgd import PALETTE, select_axes
from plot_root_id_supervision import display_match
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


def overlay(rgb, owner, matching, white=False):
    """Replace only selected mask pixels, preserving every other RGB pixel."""
    tile = rgb.copy()
    for pid, rid in matching.items():
        tile[owner == pid] = 255 if white else PALETTE[rid]
    return tile


def tags(ax, owner, matching):
    """Place sparse black IDs on small white backings beside their actual axes."""
    for pid, rid in sorted(matching.items(), key=lambda item: item[1]):
        yy, xx = np.where(owner == pid)
        if not len(xx):
            continue
        if rid == 46:
            k = np.argmin((xx - xx.mean()) ** 2 + (yy - yy.mean()) ** 2)
            offset = (-43, -3)
        else:
            k = np.argmin(yy.astype(float) + 0.001 * abs(xx - xx.mean()))
            offset = (7, -16)
        anchor = (int(xx[k]), int(yy[k]))
        position = (
            np.clip(anchor[0] + offset[0], 8, owner.shape[1] - 49),
            np.clip(anchor[1] + offset[1], 15, owner.shape[0] - 12),
        )
        ax.annotate(
            f"R{rid}",
            xy=anchor,
            xytext=position,
            fontsize=10.5,
            color="black",
            ha="left",
            va="center",
            bbox=dict(boxstyle="square,pad=0.12", facecolor="white", alpha=0.94, edgecolor="none"),
            arrowprops=dict(arrowstyle="-", color="white", lw=0.65, shrinkA=2, shrinkB=1),
        )


def comparison_grid(fig, rows, top, step):
    """Draw four matched RGB-backed views for each acquisition period."""
    fw, fh = fig.get_size_inches()
    left = 0.084
    width, gap = (0.20, 0.029) if fw == fh else (0.218, 0.011)
    height = width * fw / fh * 320 / 420
    titles = ["Original RGB", "Root-ID reference", "Selected segmentation", "TRGD ownership + ID"]
    for col, title in enumerate(titles):
        x = left + col * (width + gap)
        fig.text(x + width / 2, top + 0.015, title, ha="center", size=13.5, weight="bold")
    for row, data in enumerate(rows):
        bottom = top - height - row * step
        fig.text(
            0.043,
            bottom + height / 2,
            data["period"],
            ha="center",
            va="center",
            size=16,
            weight="bold",
        )
        for col, tile in enumerate(data["tiles"]):
            ax = fig.add_axes([left + col * (width + gap), bottom, width, height])
            ax.imshow(tile, interpolation="none")
            ax.set_axis_off()
            if col == 1:
                tags(ax, data["reference"], {rid: rid for rid in PALETTE})
            elif col == 3:
                tags(ax, data["owner"], data["matching"])
            if col == 0 and row == 0:
                ax.plot([18, 118], [294, 294], color="white", lw=2)
                ax.text(
                    68,
                    278,
                    "100 px",
                    ha="center",
                    color="black",
                    size=10,
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.5),
                )


def legend(fig, y):
    handles = [
        Line2D([0], [0], color=color / 255, lw=3, label=f"R{rid}") for rid, color in PALETTE.items()
    ]
    handles.append(
        Patch(facecolor="white", edgecolor="#777777", label="White overlay: selected mask")
    )
    fig.legend(
        handles=handles,
        loc="center",
        bbox_to_anchor=(0.54, y),
        ncol=4,
        frameon=False,
        fontsize=12,
        handlelength=1.6,
        columnspacing=2,
    )


def diagnostics(fig, results):
    """Plot measured current association losses and internal ownership evaluation."""
    report = json.loads((results / "metrics.json").read_text())
    curves = read_csv(results / "association_training_curves.csv")
    ax = fig.add_axes([0.105, 0.062, 0.36, 0.175])
    for key, label, color, ls in [
        ("training_log_loss", "Training", "black", "-"),
        ("validation_log_loss", "Validation", "#777777", "--"),
    ]:
        ax.plot(
            [int(r["iteration"]) for r in curves],
            [float(r[key]) for r in curves],
            label=label,
            color=color,
            ls=ls,
            lw=1.6,
        )
    ax.set(
        xlim=(1, 100),
        ylim=(0, 0.75),
        xlabel="Boosting iteration",
        ylabel="Pair log loss",
        title="Association-stage learning",
    )
    ax.legend(frameon=False, fontsize=11)
    ax.grid(alpha=0.12)
    ax = fig.add_axes([0.605, 0.062, 0.36, 0.175])
    for i, (split, label, color) in enumerate(
        [(1, "Validation", "#222222"), (2, "Spatial holdout", "#AAAAAA")]
    ):
        values = [
            100 * report["metrics"][split][k] for k in ["ownership_precision", "ownership_B3_F1"]
        ]
        xpos = np.arange(2) + (i - 0.5) * 0.32
        ax.bar(xpos, values, width=0.29, color=color, label=label)
        for x, value in zip(xpos, values):
            ax.text(x, value + 1.7, f"{value:.2f}", ha="center", size=11)
    ax.set(
        xticks=range(2),
        xticklabels=["Precision", "B³ F1"],
        ylim=(0, 116),
        ylabel="Ownership score (%)",
        title="Internal ownership evaluation",
    )
    ax.legend(frameon=False, fontsize=10, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.015))
    ax.grid(axis="y", alpha=0.12)
    ax.set_axisbelow(True)
    fig.text(0.035, 0.244, "B", size=19, weight="bold")
    fig.text(0.535, 0.244, "C", size=19, weight="bold")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results/association")
    parser.add_argument("--output", type=Path, default=ROOT / "figures/axis_comparison")
    args = parser.parse_args()
    style()
    args.output.mkdir(parents=True, exist_ok=True)
    tiles = args.output / "native_overlays"
    tiles.mkdir(exist_ok=True)
    cfg = json.loads((ROOT / "configs/supervision_visualization.json").read_text())
    x0, y0, x1, y1 = cfg["roi"]
    box = np.s_[y0:y1, x0:x1]
    ref = np.load(ROOT / "data/graph/root_ownership_reference.npz")
    rows, records = [], []
    for t in cfg["periods"]:
        rgb = np.array(Image.open(ROOT / "data/sequence/images" / f"{t}.png"))[box]
        truth = ref[t + "_root_id"][box]
        prediction = np.load(args.results / "predictions" / f"{t}_root_ids.npz")["root_id"][box]
        foreground = np.array(Image.open(args.results / "predictions" / f"{t}_labels.png"))[box] > 0
        matching, _ = display_match(truth, prediction)
        owner, selected = select_axes(prediction, foreground, matching, PALETTE)
        reference = np.where(np.isin(truth, list(PALETTE)), truth, -1)
        views = [
            rgb,
            overlay(rgb, reference, {rid: rid for rid in PALETTE}),
            overlay(rgb, owner, selected, white=True),
            overlay(rgb, owner, selected),
        ]
        for name, tile in zip(["rgb", "reference", "segmentation", "ownership"], views):
            Image.fromarray(tile).save(tiles / f"{t}_{name}.png")
        rows.append(
            dict(period=t, tiles=views, reference=reference, owner=owner, matching=selected)
        )
        records.extend(
            dict(
                period=t,
                predicted_local_id=int(pid),
                display_label=f"R{rid}",
                selected_pixels=int((owner == pid).sum()),
            )
            for pid, rid in selected.items()
        )
    fig = plt.figure(figsize=(12, 10.5), facecolor="white")
    fig.text(
        0.54,
        0.97,
        "Root-axis segmentation and ownership comparison",
        ha="center",
        size=17,
        weight="bold",
    )
    comparison_grid(fig, rows, top=0.91, step=0.201)
    legend(fig, 0.07)
    save(fig, args.output, "TRGD_axis_comparison", compression="tiff_adobe_deflate")
    fig = plt.figure(figsize=(14, 14), facecolor="white")
    fig.text(0.035, 0.972, "A", size=19, weight="bold")
    fig.text(
        0.54,
        0.972,
        "Root-axis segmentation and ownership comparison",
        ha="center",
        size=17,
        weight="bold",
    )
    comparison_grid(fig, rows, top=0.92, step=0.16)
    legend(fig, 0.267)
    diagnostics(fig, args.results)
    save(fig, args.output, "TRGD_comprehensive_results", compression="tiff_adobe_deflate")
    write_json(
        args.output / "display_metadata.json",
        dict(
            roi=cfg["roi"],
            periods=cfg["periods"],
            selection=records,
            palette={str(k): v.tolist() for k, v in PALETTE.items()},
            reference="Saved human root-ID supervision projected through original graph ownership; not complete pixel-instance masks.",
            prediction="Current predicted clusters, selected by one-to-one reference overlap matching for display only; selected cluster pixels are not clipped to reference support.",
            background="Original native RGB values retained outside each selected overlay; no contrast adjustment, interpolation, gap filling or mask dilation.",
            scope="Three illustrative clusters per period in one development field; display IDs do not establish persistent model tracking IDs.",
        ),
    )


if __name__ == "__main__":
    main()
