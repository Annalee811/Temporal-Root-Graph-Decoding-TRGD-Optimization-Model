"""Publication layout for current TRGD ownership, association learning and validation."""

import argparse
import json
from pathlib import Path
import sys
import numpy as np
from PIL import Image
from skimage.morphology import skeletonize
from skimage.color import lab2rgb, rgb2lab
import warnings

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rootgraph.figures import style
from rootgraph.common import read_csv
from rootgraph.optimization.ownership_figures import save
from plot_root_id_supervision import display_match
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection


def ownership_palette(root_ids):
    """Choose distinguishable, restrained colors by spacing them in CIELAB."""
    seeds = ["#83A9C4", "#72B3A3", "#D5B574"]
    seed_rgb = [np.array([int(c[i : i + 2], 16) for i in (1, 3, 5)]) / 255 for c in seeds]
    candidates = []
    for lightness in [68, 78, 86]:
        for chroma in [28, 40, 50]:
            for angle in np.arange(0, 360, 10):
                rad = np.deg2rad(angle)
                candidates.append([lightness, chroma * np.cos(rad), chroma * np.sin(rad)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        rgb = lab2rgb(np.array(candidates)[None, :, :])[0]
    lab = rgb2lab(rgb[None, :, :])[0]
    chosen = list(seed_rgb)
    for _ in range(max(0, len(root_ids) + 40 - len(chosen))):
        occupied = rgb2lab(np.array(chosen)[None, :, :])[0]
        distance = ((lab[:, None, :] - occupied[None, :, :]) ** 2).sum(-1).min(1)
        chosen.append(rgb[distance.argmax()])
    ordered = [r for r in [45, 46, 48] if r in root_ids] + [
        r for r in root_ids if r not in [45, 46, 48]
    ]
    return {
        int(r): np.rint(chosen[i] * 255).astype(np.uint8) for i, r in enumerate(ordered)
    }, chosen[len(root_ids) :]


def ownership_image(rgb, reference, prediction, matching, palette, spare):
    """Color true predicted clusters; unmatched fragments retain distinct colors."""
    segments, colors = [], []
    trace = reference >= 0 if prediction is None else (reference >= 0) & (prediction >= 0)
    owner = reference if prediction is None else prediction
    extras = sorted(
        int(i) for i in np.unique(owner[trace]) if prediction is not None and int(i) not in matching
    )
    if len(extras) > len(spare):
        raise ValueError("Insufficient reserved colors for unmatched ownership fragments.")
    extra_colors = {
        pid: np.rint(np.array(spare[i]) * 255).astype(np.uint8) for i, pid in enumerate(extras)
    }
    for rid in np.unique(owner[trace]):
        center = skeletonize(trace & (owner == rid))
        color = (
            palette[int(rid)]
            if prediction is None
            else (palette[matching[int(rid)]] if int(rid) in matching else extra_colors[int(rid)])
        )
        for dx, dy in [(1, 0), (0, 1), (1, 1), (-1, 1)]:
            yy, xx = np.where(center)
            nx, ny = xx + dx, yy + dy
            valid = (nx >= 0) & (nx < center.shape[1]) & (ny >= 0) & (ny < center.shape[0])
            xx, yy, nx, ny = xx[valid], yy[valid], nx[valid], ny[valid]
            valid = center[ny, nx]
            parts = np.stack([np.c_[xx[valid], yy[valid]], np.c_[nx[valid], ny[valid]]], axis=1)
            segments.extend(parts)
            colors.extend([np.array(color) / 255] * len(parts))
    return rgb.copy(), np.asarray(segments), colors


def focus_brackets(ax, rectangle):
    x0, y0, x1, y1 = rectangle
    for x, y, dx, dy in [(x0, y0, 1, 1), (x1, y0, -1, 1), (x0, y1, 1, -1), (x1, y1, -1, -1)]:
        ax.plot([x, x + 10 * dx], [y, y], color="white", lw=0.8)
        ax.plot([x, x], [y, y + 10 * dy], color="white", lw=0.8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results/association")
    parser.add_argument("--output", type=Path, default=ROOT / "figures/latest_trgd")
    a = parser.parse_args()
    style()
    report = json.loads((a.results / "metrics.json").read_text())
    ref = dict(np.load(ROOT / "data/graph/root_ownership_reference.npz"))
    cfg = json.loads((ROOT / "configs/supervision_visualization.json").read_text())
    x0, y0, x1, y1 = cfg["roi"]
    box = np.s_[y0:y1, x0:x1]
    focus = (160, 130, 300, 230)
    root_ids = sorted(
        set(np.concatenate([ref[t + "_root_id"][box].ravel() for t in cfg["periods"]])) - {-1}
    )
    palette, spare = ownership_palette(root_ids)
    fig = plt.figure(figsize=(12, 12), facecolor="white")
    fig.text(0.025, 0.974, "A", size=20, weight="bold")
    fig.text(0.54, 0.974, "Root-axis ownership across time", size=17, weight="bold", ha="center")
    left, width, gap = 0.13, 0.207, 0.014
    height = width * (y1 - y0) / (x1 - x0)
    matching_records = []
    insets = []
    for row, label in enumerate(["Reference", "TRGD"]):
        bottom = 0.928 - height - row * 0.20
        fig.text(
            0.065, bottom + height / 2, label, ha="center", va="center", size=14, weight="bold"
        )
        for col, t in enumerate(cfg["periods"]):
            rgb = np.array(Image.open(ROOT / "data/sequence/images" / f"{t}.png"))[box]
            truth = ref[t + "_root_id"][box]
            prediction = None
            mapping = {}
            if row:
                prediction = np.load(a.results / "predictions" / f"{t}_root_ids.npz")["root_id"][
                    box
                ]
                mapping, records = display_match(truth, prediction)
                matching_records.extend(dict(period=t, **r) for r in records)
            tile, segments, colors = ownership_image(
                rgb, truth, prediction, mapping, palette, spare
            )
            ax = fig.add_axes([left + col * (width + gap), bottom, width, height])
            ax.imshow(tile, interpolation="none")
            ax.add_collection(
                LineCollection(segments, colors=colors, linewidths=0.9, capstyle="round")
            )
            ax.set_axis_off()
            if row == 0:
                ax.set_title(t, size=16, pad=8)
            if row == 0 and col == 0:
                ax.plot([18, 118], [y1 - y0 - 25] * 2, color="white", lw=2)
                ax.text(
                    68,
                    y1 - y0 - 40,
                    "100 px",
                    ha="center",
                    size=10,
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.6),
                )
            if t == "T3":
                focus_brackets(ax, focus)
                fx0, fy0, fx1, fy1 = focus
                insets.append((tile[fy0:fy1, fx0:fx1], segments - np.array([fx0, fy0]), colors))
    fig.text(0.16, 0.460, "Junction detail · T3", size=14, weight="bold")
    fig.text(0.16, 0.432, "Color encodes root-axis ownership", size=11)
    fig.text(0.16, 0.412, "Matched display palette across periods", size=11)
    for i, (tile, segments, colors) in enumerate(insets):
        ax = fig.add_axes([0.635 + i * 0.165, 0.403, 0.135, 0.135 * 100 / 140])
        ax.imshow(tile, interpolation="none")
        ax.add_collection(LineCollection(segments, colors=colors, linewidths=1.0, capstyle="round"))
        ax.set_axis_off()
        ax.set_title(["Reference", "TRGD"][i], size=11, pad=4)

    fig.text(0.025, 0.365, "B", size=20, weight="bold")
    ax = fig.add_axes([0.105, 0.105, 0.365, 0.235])
    curves = read_csv(a.results / "association_training_curves.csv")
    epoch = np.array([int(r["iteration"]) for r in curves])
    for key, label, color, ls in [
        ("training_log_loss", "Training", "black", "-"),
        ("validation_log_loss", "Validation", "#777777", "--"),
    ]:
        ax.plot(epoch, [float(r[key]) for r in curves], color=color, ls=ls, lw=1.7, label=label)
    ax.set(
        xlim=(1, 100),
        ylim=(0, 0.75),
        xlabel="Boosting iteration",
        ylabel="Pair log loss",
        title="Association-stage learning",
    )
    ax.legend(frameon=False, fontsize=12, loc="upper right")
    ax.grid(alpha=0.12)

    fig.text(0.525, 0.365, "C", size=20, weight="bold")
    ax = fig.add_axes([0.605, 0.105, 0.365, 0.235])
    for i, (split, label, color) in enumerate(
        [(1, "Validation", "#222222"), (2, "Spatial holdout", "#AAAAAA")]
    ):
        m = report["metrics"][split]
        values = [100 * m[k] for k in ["ownership_precision", "ownership_B3_F1"]]
        xpos = np.arange(2) + (i - 0.5) * 0.32
        ax.bar(xpos, values, width=0.29, color=color, label=label)
        for x, value in zip(xpos, values):
            ax.text(x, value + 1.5, f"{value:.2f}", ha="center", size=12)
    ax.set(
        xticks=range(2),
        xticklabels=["Precision", "B³ F1"],
        ylim=(0, 116),
        ylabel="Ownership score (%)",
        title="Latest ownership evaluation",
    )
    ax.legend(frameon=False, fontsize=10, loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=2)
    ax.grid(axis="y", alpha=0.12)
    ax.set_axisbelow(True)
    fig.text(
        0.54,
        0.033,
        "Fixed foreground · Latest TRGD only · Internal development evaluation",
        ha="center",
        size=12,
    )
    save(fig, a.output, "TRGD_latest_results", compression="tiff_adobe_deflate")
    from rootgraph.common import write_csv, write_json

    write_csv(a.output / "display_ID_matching.csv", matching_records)
    write_json(
        a.output / "layout.json",
        dict(
            roi=cfg["roi"],
            periods=cfg["periods"],
            reference_palette={str(k): v.tolist() for k, v in palette.items()},
            focus_period="T3",
            focus_local=focus,
            style="Muted categorical root-axis colors without ID tags or leaders; paired junction insets; latest model only.",
        ),
    )


if __name__ == "__main__":
    main()
