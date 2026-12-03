"""Show selected predicted root axes, their extraction and ownership labels."""

import argparse
import json
from pathlib import Path
import sys
import numpy as np
from PIL import Image
from skimage.morphology import skeletonize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rootgraph.figures import style
from rootgraph.common import read_csv, write_csv, write_json
from rootgraph.optimization.ownership_figures import save
from plot_root_id_supervision import display_match
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

PALETTE = {
    45: np.array([78, 121, 167], np.uint8),
    46: np.array([73, 143, 125], np.uint8),
    48: np.array([188, 152, 84], np.uint8),
}


def select_axes(prediction, foreground, matching, reference_ids):
    """Select complete predicted clusters; reference matching supplies display names only."""
    selected = {pid: rid for pid, rid in matching.items() if rid in reference_ids}
    mask = foreground & np.isin(prediction, list(selected))
    owner = np.where(mask, prediction, -1).astype(np.int32)
    return owner, selected


def axis_segments(owner, matching):
    """Trace each selected predicted cluster independently without adding foreground."""
    segments, colors = [], []
    for pid, rid in matching.items():
        center = skeletonize(owner == pid)
        yy, xx = np.where(center)
        for dx, dy in [(1, 0), (0, 1), (1, 1), (-1, 1)]:
            nx, ny = xx + dx, yy + dy
            valid = (nx >= 0) & (nx < center.shape[1]) & (ny >= 0) & (ny < center.shape[0])
            sx, sy, nx, ny = xx[valid], yy[valid], nx[valid], ny[valid]
            valid = center[ny, nx]
            parts = np.stack([np.c_[sx[valid], sy[valid]], np.c_[nx[valid], ny[valid]]], axis=1)
            segments.extend(parts)
            colors.extend([PALETTE[rid] / 255] * len(parts))
    return np.asarray(segments).reshape(-1, 2, 2), colors


def label_axes(ax, owner, matching):
    """Place three understated reference-aligned ID labels on the isolated-axis view."""
    placed = []
    height, width = owner.shape
    for pid, rid in sorted(matching.items(), key=lambda item: item[1]):
        yy, xx = np.where(owner == pid)
        if not len(xx):
            continue
        k = (
            np.argmin((xx - xx.mean()) ** 2 + (yy - yy.mean()) ** 2)
            if rid == 46
            else np.argmin(yy.astype(float) + 0.001 * np.abs(xx - xx.mean()))
        )
        label = f"R{rid}"
        offsets = (
            [(-55, 0), (-55, -30), (10, 25)]
            if rid == 46
            else [(10, -12), (10, 25), (-48, -12), (-48, 25)]
        )
        for dx, dy in offsets:
            x = float(np.clip(xx[k] + dx, 8, width - 52))
            y = float(np.clip(yy[k] + dy, 22, height - 12))
            if not any(abs(x - a) < 57 and abs(y - b) < 29 for a, b in placed):
                break
        placed.append((x, y))
        ax.text(x, y, label, color="black", fontsize=11.5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results/association")
    parser.add_argument("--output", type=Path, default=ROOT / "figures/latest_trgd")
    a = parser.parse_args()
    style()
    a.output.mkdir(parents=True, exist_ok=True)
    report = json.loads((a.results / "metrics.json").read_text())
    ref = dict(np.load(ROOT / "data/graph/root_ownership_reference.npz"))
    cfg = json.loads((ROOT / "configs/supervision_visualization.json").read_text())
    x0, y0, x1, y1 = cfg["roi"]
    box = np.s_[y0:y1, x0:x1]
    fig = plt.figure(figsize=(12, 12), facecolor="white")
    fig.text(0.025, 0.974, "A", size=20, weight="bold")
    fig.text(
        0.54,
        0.974,
        "Selected root-axis extraction and ownership",
        size=17,
        weight="bold",
        ha="center",
    )
    left, width, gap = 0.13, 0.207, 0.014
    height = width * (y1 - y0) / (x1 - x0)
    matching_records = []
    selected_records = []
    output_axes = a.output / "selected_axes"
    output_axes.mkdir(exist_ok=True)
    for col, t in enumerate(cfg["periods"]):
        rgb = np.array(Image.open(ROOT / "data/sequence/images" / f"{t}.png"))[box]
        prediction = np.load(a.results / "predictions" / f"{t}_root_ids.npz")["root_id"][box]
        foreground = np.array(Image.open(a.results / "predictions" / f"{t}_labels.png"))[box] > 0
        matching, records = display_match(ref[t + "_root_id"][box], prediction)
        matching_records.extend(dict(period=t, **r) for r in records)
        owner, selected = select_axes(prediction, foreground, matching, PALETTE)
        mask = owner >= 0
        assert not (mask & ~foreground).any()
        extracted = np.full_like(rgb, 247)
        extracted[mask] = rgb[mask]
        Image.fromarray(extracted).save(output_axes / f"{t}_extracted_axes.png")
        Image.fromarray((mask * 255).astype(np.uint8)).save(output_axes / f"{t}_selected_mask.png")
        np.savez_compressed(output_axes / f"{t}_selected_ids.npz", root_id=owner)
        segments, colors = axis_segments(owner, selected)
        for pid, rid in sorted(selected.items()):
            selected_records.append(
                dict(
                    period=t,
                    display_label=f"R{rid}",
                    predicted_local_id=int(pid),
                    selected_pixels=int((owner == pid).sum()),
                )
            )
        for row, label in enumerate(["Original\nRGB", "Extracted\naxes", "Axis\nownership"]):
            bottom = 0.928 - height - row * 0.19
            if col == 0:
                fig.text(
                    0.065,
                    bottom + height / 2,
                    label,
                    size=14,
                    weight="bold",
                    ha="center",
                    va="center",
                )
            ax = fig.add_axes([left + col * (width + gap), bottom, width, height])
            tile = rgb if row == 0 else extracted if row == 1 else np.full_like(rgb, 247)
            ax.imshow(tile, interpolation="none")
            ax.set_axis_off()
            if row == 0:
                ax.set_title(t, size=16, pad=8)
            if row == 2:
                ax.add_collection(
                    LineCollection(segments, colors=colors, linewidths=1.15, capstyle="round")
                )
                label_axes(ax, owner, selected)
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
    # A separate square-format figure exposes only the requested ownership axes.
    fig2, axes = plt.subplots(2, 2, figsize=(8, 7), layout="constrained")
    fig2.set_constrained_layout_pads(w_pad=0.06, h_pad=0.10)
    for ax, t in zip(axes.flat, cfg["periods"]):
        owner = np.load(output_axes / f"{t}_selected_ids.npz")["root_id"]
        selected = {
            int(r["predicted_local_id"]): int(r["display_label"][1:])
            for r in selected_records
            if r["period"] == t
        }
        segments, colors = axis_segments(owner, selected)
        ax.imshow(np.full((*owner.shape, 3), 247, np.uint8), interpolation="none")
        ax.add_collection(
            LineCollection(segments, colors=colors, linewidths=1.25, capstyle="round")
        )
        label_axes(ax, owner, selected)
        ax.set_axis_off()
        ax.set_title(t, size=15, pad=6)
    fig2.suptitle("Selected root-axis ownership", size=17, weight="bold")
    save(fig2, a.output, "TRGD_selected_axis_ownership", compression="tiff_adobe_deflate")
    write_csv(a.output / "display_ID_matching.csv", matching_records)
    write_csv(output_axes / "selected_axis_labels.csv", selected_records)
    write_json(
        a.output / "layout.json",
        dict(
            roi=cfg["roi"],
            periods=cfg["periods"],
            selected_reference_ids=list(PALETTE),
            reference_palette={str(k): v.tolist() for k, v in PALETTE.items()},
            style="Original RGB, isolated selected axes, and colored selected ownership with sparse ID labels.",
            selection_scope="Three representative predicted ownership clusters per period, selected by fixed reference-aligned display IDs; not all roots or all fragments of a reference root.",
            extraction="Original RGB values within selected predicted ownership and fixed foreground; neutral background elsewhere.",
        ),
    )


if __name__ == "__main__":
    main()
