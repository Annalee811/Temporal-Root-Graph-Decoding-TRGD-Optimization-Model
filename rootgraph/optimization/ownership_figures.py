"""Publication figures for measured root-ownership decoding and identity training."""

from pathlib import Path
import json, pickle
import numpy as np
from PIL import Image
from ..figures import style
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Rectangle
import matplotlib.pyplot as plt


def save(fig, output, name, compression="tiff_lzw"):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    fig.savefig(output / (name + ".pdf"), dpi=600, facecolor="white")
    fig.savefig(output / (name + ".png"), dpi=300, facecolor="white")
    fig.savefig(
        output / (name + ".tiff"),
        dpi=600,
        facecolor="white",
        pil_kwargs={"compression": compression},
    )
    plt.close(fig)


def plot(baseline, recommended, report, reference, curves, output):
    """Show a known validation association and exact complete-decoding metrics."""
    from ..common import ROOT, write_json

    style()
    baseline = Path(baseline)
    recommended = Path(recommended)
    output = Path(output)
    ref = dict(np.load(reference))
    meta = json.loads((recommended / "cache/ownership_association.json").read_text())
    snapshots = pickle.loads((baseline / "cache/axis/root_axis_snapshots.pkl").read_bytes())
    eligible = []
    for link in meta["accepted"]:
        t = link["period"]
        owner = np.load(baseline / "cache/junction/ownership" / (t + "_axis_owner.npz"))["axis"]
        roots = ref[t + "_root_id"]
        selected = []
        for key in ["axis_a", "axis_b"]:
            use = (owner == link[key]) & (roots >= 0) & (ref["spatial_split"] == 1)
            ids, count = np.unique(roots[use], return_counts=True)
            selected.append(
                (int(ids[count.argmax()]), float(count.max() / count.sum()))
                if len(ids) and count.sum() >= 10
                else (-1, 0)
            )
        if (
            selected[0][0] >= 0
            and selected[0][0] == selected[1][0]
            and min(v[1] for v in selected) >= 0.95
        ):
            eligible.append((link["distance_px"], link, selected[0][0]))
    if not eligible:
        raise ValueError(
            "No reference-supported validation association available for illustration."
        )
    _, link, rid = max(eligible, key=lambda z: z[0])
    t = link["period"]
    a, b = link["axis_a"], link["axis_b"]
    point = np.mean([link["point_a"], link["point_b"]], axis=0)
    im = np.array(Image.open(ROOT / "data/sequence/images" / (t + ".png")))
    x0 = int(np.clip(point[0] - 80, 0, im.shape[1] - 160))
    y0 = int(np.clip(point[1] - 80, 0, im.shape[0] - 160))
    box = (slice(y0, y0 + 160), slice(x0, x0 + 160))
    truth = ref[t + "_root_id"][box]
    old = np.load(baseline / "cache/junction/ownership" / (t + "_axis_owner.npz"))["axis"][box]
    new = np.load(recommended / "cache/junction/ownership" / (t + "_axis_owner.npz"))["axis"][box]
    fig = plt.figure(figsize=(11.2, 8.9), facecolor="white")
    fig.text(0.035, 0.965, "A", fontsize=20, fontweight="bold")
    fig.text(
        0.09, 0.967, "Reference-supported root-fragment association", fontsize=16, fontweight="bold"
    )
    left, width, gap = 0.09, 0.21, 0.015
    height = width * 11.2 / 8.9
    for i, title in enumerate(["RGB", "Reference ownership", "TRGD", "TRGD + identity decoder"]):
        ax = fig.add_axes([left + i * (width + gap), 0.60, width, height])
        tile = im[box].copy()
        if i == 1:
            tile[truth == rid] = [40, 170, 155]
        if i == 2:
            tile[old == a] = [40, 170, 155]
            tile[old == b] = [201, 142, 220]
        if i == 3:
            joined = int(new[int(link["point_a"][1]) - y0, int(link["point_a"][0]) - x0])
            tile[new == joined] = [40, 170, 155]
        ax.imshow(tile, interpolation="none")
        ax.set_axis_off()
        ax.set_title(title, fontsize=14, fontweight="bold", pad=9)
        center = point - [x0, y0]
        ax.add_patch(Circle(center, 10, fill=False, edgecolor="white", lw=1.2))
        if i == 0:
            ax.text(
                0.03,
                0.94,
                t,
                transform=ax.transAxes,
                va="top",
                bbox=dict(facecolor="white", edgecolor="none", pad=1),
                fontsize=14,
            )
            ax.add_patch(Rectangle((6, 132), 44, 23, facecolor="white", edgecolor="none"))
            ax.plot([10, 42], [149, 149], color="black", lw=2)
            ax.text(26, 145, "32 px", ha="center", fontsize=12)
        label = ["", f"Reference root {rid}", f"Local IDs {a}, {b}", "Shared local ID"][i]
        ax.text(0.5, -0.045, label, transform=ax.transAxes, ha="center", va="top", fontsize=13)
    fig.text(
        0.535,
        0.535,
        "Colors indicate local root-instance ownership; root/background and temporal labels are unchanged.",
        ha="center",
        fontsize=12,
    )
    ax = fig.add_axes([0.15, 0.14, 0.32, 0.30])
    base = report["metrics"][0][1]
    best = report["metrics"][1][1]
    labels = ["Precision", "Recall", "B³ F1"]
    keys = ["ownership_precision", "ownership_recall", "ownership_B3_F1"]
    for y, (label, key) in enumerate(zip(labels, keys)):
        x0v = 100 * base[key]
        x1v = 100 * best[key]
        ax.plot([x0v, x1v], [y, y], color="#888888", lw=1.5)
        ax.plot(x0v, y, "o", mfc="white", mec="#777777", ms=7)
        ax.plot(x1v, y, "s", color="#2166AC", ms=6)
        ax.annotate(
            f"{x0v:.2f}",
            (x0v, y),
            xytext=(-12, 12),
            textcoords="offset points",
            ha="center",
            fontsize=13,
        )
        ax.annotate(
            f"{x1v:.2f}",
            (x1v, y),
            xytext=(12, -19),
            textcoords="offset points",
            ha="center",
            fontsize=13,
            fontweight="bold",
        )
    ax.set(
        yticks=np.arange(3),
        yticklabels=labels,
        xlim=(55, 102),
        ylim=(2.5, -0.5),
        xlabel="Ownership score (%)",
    )
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", alpha=0.15)
    fig.text(0.035, 0.465, "B", fontsize=20, fontweight="bold")
    fig.text(0.30, 0.47, "Validation ownership", ha="center", fontsize=15, fontweight="bold")
    ax = fig.add_axes([0.61, 0.14, 0.35, 0.30])
    baseline_rows = report["metrics"][0]
    frozen = report["metrics"][1]
    trained = report["metrics"][2]
    gain = 100 * np.array(
        [b["ownership_B3_F1"] - a["ownership_B3_F1"] for a, b in zip(baseline_rows, frozen)]
    )
    alternative = 100 * np.array(
        [b["ownership_B3_F1"] - a["ownership_B3_F1"] for a, b in zip(baseline_rows, trained)]
    )
    ax.bar(np.arange(3), gain, width=0.5, color="#82B4CE", label="Frozen identity decoder")
    ax.plot(
        np.arange(3), alternative, "^", color="#CB8B2F", ms=7, label="Fine-tuned identity candidate"
    )
    for x, y in enumerate(gain):
        ax.text(x, y + 0.009, f"+{y:.3f}", ha="center", fontsize=13)
    ax.axhline(0, color="#555555", lw=0.8)
    ax.set(
        xticks=np.arange(3),
        xticklabels=["Training", "Validation", "Spatial\nholdout"],
        ylim=(-0.025, 0.25),
        ylabel="Δ B³ F1 (pp)",
    )
    ax.grid(axis="y", alpha=0.15)
    fig.text(0.54, 0.465, "C", fontsize=20, fontweight="bold")
    fig.text(
        0.785,
        0.47,
        "Change in complete-decoding score",
        ha="center",
        fontsize=15,
        fontweight="bold",
    )
    fig.legend(
        handles=[
            Line2D([], [], marker="o", mfc="white", mec="#777777", ls="", label="TRGD"),
            Line2D([], [], marker="s", color="#2166AC", ls="", label="TRGD + identity decoder"),
        ],
        loc="lower left",
        bbox_to_anchor=(0.11, 0.025),
        ncol=2,
        frameon=False,
        fontsize=13,
    )
    fig.legend(
        handles=[
            Rectangle((0, 0), 1, 1, facecolor="#82B4CE", label="Frozen decoder"),
            Line2D([], [], marker="^", color="#CB8B2F", ls="", label="Fine-tuned candidate"),
        ],
        loc="lower left",
        bbox_to_anchor=(0.56, 0.025),
        ncol=2,
        frameon=False,
        fontsize=12,
    )
    save(fig, output, "TRGD_ownership_refinement")
    write_json(
        output / "illustrative_association.json",
        dict(link, reference_root_id=rid, crop=[x0, y0, x0 + 160, y0 + 160]),
    )
    d = np.load(curves)
    v = d["values"]
    col = d["columns"].tolist()
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.3))
    fig.subplots_adjust(left=0.08, right=0.985, bottom=0.22, top=0.78, wspace=0.42)
    for ax, name, title, tag in zip(
        axes,
        ["training_loss", "validation_pair_AP", "validation_temporal_AP"],
        ["Training objective", "Validation root-arm AP", "Validation identity AP"],
        "ABC",
    ):
        ax.plot(v[:, 0], v[:, col.index(name)], color="#2166AC", lw=1.5)
        if report["selection"].get("candidate_selected_epoch"):
            ax.axvline(
                report["selection"]["candidate_selected_epoch"], color="#777777", ls="--", lw=1
            )
        ax.set(
            xlabel="Epoch",
            ylabel="Loss" if name == "training_loss" else "Average precision",
            title=title,
        )
        ax.text(-0.15, 1.08, tag, transform=ax.transAxes, fontsize=18, fontweight="bold")
        ax.grid(alpha=0.15)
    save(fig, output, "TRGD_identity_training_candidate")
