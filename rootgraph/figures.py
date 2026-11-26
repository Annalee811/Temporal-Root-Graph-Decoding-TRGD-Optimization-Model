"""Scientific figures generated from model predictions and measured pixel statistics."""

from pathlib import Path
import os, json
import numpy as np
from PIL import Image
from .common import ROOT, read_csv, read_json, sequence, rgb, mask

os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(ROOT / ".cache"))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D


def style():
    """Configure embedded Times New Roman text for reproducible vector output."""
    folder = os.environ.get("ROOTGRAPH_FONT_DIR")
    if folder:
        for p in Path(folder).glob("*"):
            if p.suffix.lower() == ".ttf":
                font_manager.fontManager.addfont(str(p))
    try:
        font_manager.findfont("Times New Roman", fallback_to_default=False)
    except ValueError as exc:
        raise RuntimeError(
            "Set ROOTGRAPH_FONT_DIR to a directory containing Times New Roman TTF files."
        ) from exc
    plt.rcParams.update(
        {
            "font.family": "Times New Roman",
            "font.size": 14,
            "axes.labelsize": 14,
            "axes.titlesize": 14,
            "axes.titleweight": "bold",
            "axes.labelweight": "bold",
            "xtick.labelsize": 14,
            "ytick.labelsize": 14,
            "legend.fontsize": 14,
            "text.color": "black",
            "axes.labelcolor": "black",
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def save(fig, folder, name):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / (name + ".pdf"), dpi=350, facecolor="white")
    fig.savefig(folder / (name + ".png"), dpi=300, facecolor="white")
    plt.close(fig)


def segmentation_figure(evaluation, output):
    """Draw ROC, operating-point scores, skeleton agreement and row-normalized counts."""
    style()
    evaluation = Path(evaluation)
    m = read_json(evaluation / "metrics.json")
    roc = np.load(evaluation / "roc.npz")
    rows = read_csv(evaluation / "per_image.csv")
    fig, axes = plt.subplots(2, 2, figsize=(10, 9), layout="constrained")
    ax = axes[0, 0]
    ax.plot(roc["fpr"], roc["tpr"], color="#3776B9", lw=1.8, label=f"AUC = {m['AUC']:.4f}")
    ax.plot([0, 1], [0, 1], color="#858585", ls="--", lw=1)
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title="Root/background ROC")
    ax.legend(frameon=False, loc="lower right")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax = axes[0, 1]
    keys = ["Precision", "Recall", "Dice", "IoU"]
    vals = [100 * m[k] for k in keys]
    ax.bar(keys, vals, color="#82B4CE", width=0.6)
    for i, v in enumerate(vals):
        ax.text(i, v + 1, f"{v:.2f}", ha="center")
    ax.set(ylim=(0, 110), ylabel="Score (%)", title="Root foreground metrics")
    ax = axes[1, 0]
    x = np.array([float(r["reference_length_px"]) for r in rows])
    y = np.array([float(r["predicted_length_px"]) for r in rows])
    end = max(x.max(), y.max()) * 1.06
    ax.scatter(x, y, color="#3776B9", s=30, alpha=0.7)
    ax.plot([0, end], [0, end], color="#777777", ls="--")
    ax.set(
        xlim=(0, end),
        ylim=(0, end),
        xlabel="Reference skeleton length (px)",
        ylabel="Predicted skeleton length (px)",
        title="Parent-image agreement",
    )
    ax.text(
        0.03,
        0.97,
        f"R² = {m['length_R2']:.4f}\nRMSE = {m['length_RMSE_px']:.1f} px",
        transform=ax.transAxes,
        va="top",
    )
    ax = axes[1, 1]
    cm = np.array([[m["TN"], m["FP"]], [m["FN"], m["TP"]]])
    norm = cm / cm.sum(1, keepdims=True)
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1, alpha=0.65)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{norm[i, j] * 100:.1f}%\nn = {cm[i, j]:,}", ha="center", va="center")
    ax.set(
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=["Background", "Root"],
        yticklabels=["Background", "Root"],
        xlabel="Prediction",
        ylabel="Reference",
        title="Confusion matrix",
    )
    for letter, ax in zip("ABCD", axes.ravel()):
        ax.text(-0.12, 1.08, letter, transform=ax.transAxes, fontsize=20, fontweight="bold")
    save(fig, output, "segmentation_evaluation")


def temporal_figure(manifest, classification, optimization, evaluation, output):
    """Draw two-class comparison, coupled inference ablation and matched native crops."""
    style()
    rows = read_csv(Path(evaluation) / "metrics.csv")
    a, b = rows
    meta, frames = sequence(manifest)
    ref = Path(manifest).resolve().parent / meta.get("reference", "reference")
    fig = plt.figure(figsize=(14, 14.2), facecolor="white")
    gold = "#E69F00"
    blue = "#3776B9"
    off = "#8A6B75"
    on = "#256B98"
    keys = ["Precision", "Recall", "Dice", "IoU"]
    x = np.arange(4)
    text = lambda xx, yy, t, ha="left", bold=False, size=14: fig.text(
        xx,
        yy,
        t,
        ha=ha,
        va="center",
        fontweight="bold" if bold else "normal",
        fontsize=size,
        color="black",
    )
    ax = fig.add_axes([0.085, 0.76, 0.315, 0.195])
    for cls, col in [("new_root", gold), ("existing_root", blue)]:
        for i, row in enumerate([a, b]):
            v = np.array([100 * float(row[cls + "_" + k]) for k in keys])
            ax.plot(
                x,
                v,
                color=col,
                lw=1.6,
                ls="--" if i == 0 else "-",
                marker="o" if i == 0 else "s",
                mfc="white" if i == 0 else col,
                ms=5,
            )
            dx, dy = {
                ("existing_root", 0): (-17, 15),
                ("existing_root", 1): (17, 2),
                ("new_root", 0): (-17, -17),
                ("new_root", 1): (17, -12),
            }[cls, i]
            for xx, y, k in zip(x, v, keys):
                ax.annotate(
                    f"{y:.2f}",
                    (xx, y),
                    xytext=(dx, dy),
                    textcoords="offset points",
                    ha="center",
                    va="center",
                    fontsize=14,
                    fontweight="bold" if k == "Dice" else "normal",
                )
    ax.set(xlim=(-0.48, 3.58), ylim=(0, 118), ylabel="Score (%)")
    ax.set_xticks(x, keys)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.tick_params(axis="x", length=0, pad=8)
    ax.grid(axis="y", alpha=0.12)
    first = ax.legend(
        handles=[
            Line2D([], [], color=gold, label="New root"),
            Line2D([], [], color=blue, label="Existing root"),
        ],
        loc="lower center",
        bbox_to_anchor=(0.52, 0.25),
        ncol=2,
        frameon=False,
        columnspacing=1,
        handlelength=2,
    )
    ax.add_artist(first)
    ax.legend(
        handles=[
            Line2D(
                [], [], color="#51565C", ls="--", marker="o", mfc="white", ms=5, label="Classifier"
            ),
            Line2D([], [], color="#51565C", marker="s", ms=5, label="TRGD"),
        ],
        loc="lower center",
        bbox_to_anchor=(0.52, 0.08),
        ncol=2,
        frameon=False,
        columnspacing=1,
        handlelength=2,
    )
    text(0.245, 0.979, "Two-class comparison", "center", True)
    text(
        0.245,
        0.705,
        f"Macro Dice {100 * float(a['macro_Dice']):.2f}% → {100 * float(b['macro_Dice']):.2f}%",
        "center",
        True,
    )
    for letter, rect, labels, fields, title, left, right, delta in [
        (
            "B",
            [0.48, 0.76, 0.19, 0.195],
            ["New root", "Existing root", "Macro Dice"],
            ["new_root_Dice", "existing_root_Dice", "macro_Dice"],
            "Class-wise Dice",
            78,
            110,
            104.8,
        ),
        (
            "C",
            [0.785, 0.76, 0.2, 0.195],
            keys,
            ["new_root_" + k for k in keys],
            "New-root performance",
            66,
            112,
            106.8,
        ),
    ]:
        q = fig.add_axes(rect)
        ys = np.arange(len(labels))[::-1]
        for y, k in zip(ys, fields):
            u, v = (100 * float(a[k]), 100 * float(b[k]))
            q.plot([u, v], [y, y], color="#9A9A9A", lw=1.5)
            q.scatter(u, y, s=52, facecolors="white", edgecolors=off, lw=1.5, zorder=3)
            q.scatter(v, y, s=48, marker="s", color=on, zorder=3)
            q.text(u, y + 0.17, f"{u:.2f}", ha="center")
            q.text(v, y - 0.29, f"{v:.2f}", ha="center", fontweight="bold")
            q.text(delta, y, f"{v - u:+.2f}", ha="center", va="center")
        q.set(
            xlim=(left, right),
            ylim=(-0.5, len(labels) - 0.4),
            yticks=ys,
            yticklabels=labels,
            xlabel="Dice (%)" if letter == "B" else "Score (%)",
        )
        q.set_xticks([80, 85, 90, 95, 100] if letter == "B" else [70, 80, 90, 100])
        q.spines["left"].set_visible(False)
        q.tick_params(axis="y", length=0, pad=9)
        q.grid(axis="x", alpha=0.12)
        q.text(delta, len(labels) - 0.55, "Δ (pp)", ha="center")
        text(rect[0] + rect[2] / 2, 0.979, title, "center", True)
    fig.legend(
        handles=[
            Line2D([], [], ls="", marker="o", mfc="white", mec=off, label="TRGD off"),
            Line2D([], [], ls="", marker="s", color=on, label="TRGD on"),
        ],
        loc="center",
        bbox_to_anchor=(0.73, 0.705),
        ncol=2,
        frameon=False,
        columnspacing=3,
    )
    for letter, xx in [("A", 0.025), ("B", 0.435), ("C", 0.715)]:
        text(xx, 0.973, letter, bold=True, size=20)
    roi = (865, 650, 1285, 970)
    left = 0.13
    gap = 0.006
    w = (0.965 - left - 3 * gap) / 4
    h = w * 14 / 14.2 * 320 / 420
    gy = 0.0045
    top = 0.035 + 4 * h + 3 * gy
    text(0.082, top + 0.024, "D", bold=True, size=20)
    for j, name in enumerate(["Original RGB", "Reference", "Temporal classifier", "TRGD"]):
        text(left + j * (w + gap) + w / 2, top + 0.024, name, "center", True)
    for i, f in enumerate(frames):
        t = f["period"]
        image = rgb(f["path"])
        load = lambda p: mask(p)
        g = load(ref / (t + "_labels.png"))
        p = load(Path(classification) / (t + "_labels.png"))
        q = load(Path(optimization) / (t + "_labels.png"))
        arrays = [image]
        for labels in [g, p, q]:
            v = image.copy()
            for code, col in {1: [55, 118, 185], 2: [230, 159, 0]}.items():
                v[labels == code] = [255, 255, 255] if i == 0 else col
            arrays.append(v)
        y = top - (i + 1) * h - i * gy
        text(0.09, y + h / 2, t, "center", True)
        for j, arr in enumerate(arrays):
            tile = arr[roi[1] : roi[3], roi[0] : roi[2]]
            q = fig.add_axes([left + j * (w + gap), y, w, h])
            q.imshow(tile, interpolation="none")
            q.set_axis_off()
            if i == j == 0:
                q.plot([18, 118], [302, 302], color="white", lw=1.5)
                q.text(
                    68,
                    281,
                    "100 px",
                    ha="center",
                    va="bottom",
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.5),
                )
    save(fig, output, "temporal_evaluation")


def training_figure(curves, output):
    """Plot numeric learning curves generated by a training entry point."""
    style()
    d = np.load(curves)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(d["epoch"], d["training_loss"], label="Training loss")
    ax.set(xlabel="Epoch", ylabel="Loss")
    ax.legend(frameon=False)
    save(fig, output, "training_curve")
