"""Plot reference ownership, complete TRGD decoding and measured continuity gains."""

import argparse
import csv
import json
from pathlib import Path
import sys
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rootgraph.figures import style
from rootgraph.optimization.ownership_figures import save
from rootgraph.optimization.ownership_display import trace_and_tags, draw_tags
from plot_root_id_supervision import display_match
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--predictions", type=Path, default=ROOT / "results/continuity/predictions")
    p.add_argument("--report", type=Path, default=ROOT / "results/continuity/comparison.json")
    p.add_argument("--output", type=Path, default=ROOT / "figures/continuity")
    a = p.parse_args()
    style()
    ref = dict(np.load(ROOT / "data/graph/root_ownership_reference.npz"))
    cfg = json.loads((ROOT / "configs/supervision_visualization.json").read_text())
    report = json.loads(a.report.read_text())
    x0, y0, x1, y1 = cfg["roi"]
    box = np.s_[y0:y1, x0:x1]
    fig = plt.figure(figsize=(12, 12), facecolor="white")
    fig.text(0.022, 0.974, "A", size=20, weight="bold")
    fig.text(
        0.54, 0.974, "Root ownership with learned continuity", size=17, weight="bold", ha="center"
    )
    width, gap = 0.207, 0.014
    height = width * (y1 - y0) / (x1 - x0)
    rows = ["Human root-ID\nreference", "TRGD\nprevious", "TRGD\ncontinuity"]
    matches = []
    for row, title in enumerate(rows):
        bottom = 0.93 - height - row * 0.18
        fig.text(
            0.068, bottom + height / 2, title, size=14, weight="bold", ha="center", va="center"
        )
        for col, t in enumerate(cfg["periods"]):
            rgb = np.array(Image.open(ROOT / "data/sequence/images" / f"{t}.png"))[box].copy()
            truth = ref[t + "_root_id"][box]
            mapping, pred = {}, None
            if row:
                folder = ROOT / "results/ownership/predictions" if row == 1 else a.predictions
                pred = np.load(folder / f"{t}_root_ids.npz")["root_id"][box]
                mapping, records = display_match(truth, pred)
                matches.extend(dict(model=title.replace("\n", " "), period=t, **r) for r in records)
            rgb, tags = trace_and_tags(
                rgb, truth, pred, matching=mapping, limit=cfg["root_id_labels_per_tile"]
            )
            ax = fig.add_axes([0.13 + col * (width + gap), bottom, width, height])
            ax.imshow(rgb, interpolation="none")
            ax.set_axis_off()
            draw_tags(ax, tags, truth.shape, reserve_scale=row == 0 and col == 0)
            if row == 0:
                ax.set_title(t, size=16, pad=8)
            if row == 0 and col == 0:
                ax.plot([18, 118], [y1 - y0 - 25] * 2, color="white", lw=2.5)
                ax.text(
                    68,
                    y1 - y0 - 40,
                    "100 px",
                    ha="center",
                    size=11,
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.6),
                )
    fig.text(
        0.54,
        0.366,
        "White: root traces; R#: reference-aligned ID; P#: unmatched fragment ID.",
        ha="center",
        size=12,
    )
    for panel, split, left, title in [
        ("B", 1, 0.12, "Validation ownership"),
        ("C", 2, 0.62, "Spatial-holdout ownership"),
    ]:
        fig.text(left - 0.095, 0.278, panel, size=20, weight="bold")
        ax = fig.add_axes([left, 0.09, 0.34, 0.17])
        keys = ["ownership_precision", "ownership_recall", "ownership_B3_F1"]
        for y, key in enumerate(keys):
            old, new = [100 * report[k][split][key] for k in ["baseline", "continuity"]]
            ax.plot([old, new], [y, y], color="#999999", lw=1.3)
            ax.plot(old, y, "o", mfc="white", mec="#777777", ms=6)
            ax.plot(new, y, "s", color="black", ms=6)
            ax.annotate(
                f"{old:.2f}",
                (old, y),
                xytext=(0, -14),
                textcoords="offset points",
                ha="center",
                size=11,
            )
            ax.annotate(
                f"{new:.2f}",
                (new, y),
                xytext=(0, 8),
                textcoords="offset points",
                ha="center",
                size=11,
                weight="bold",
            )
        ax.set(
            yticks=range(3),
            yticklabels=["Precision", "Recall", "B³ F1"],
            ylim=(2.6, -0.6),
            xlim=(55, 102),
            xlabel="Ownership score (%)",
            title=title,
        )
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", alpha=0.14)
    fig.legend(
        handles=[
            Line2D(
                [],
                [],
                marker="o",
                linestyle="none",
                mfc="white",
                mec="#777777",
                label="Previous TRGD",
            ),
            Line2D(
                [], [], marker="s", linestyle="none", color="black", label="TRGD with continuity"
            ),
        ],
        loc="center",
        bbox_to_anchor=(0.54, 0.027),
        ncol=2,
        frameon=False,
        fontsize=12,
    )
    save(fig, a.output, "TRGD_continuity_comparison", compression="tiff_adobe_deflate")
    with (a.output / "display_matching.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(matches[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(matches)


if __name__ == "__main__":
    main()
