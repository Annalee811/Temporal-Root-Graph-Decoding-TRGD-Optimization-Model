"""Export prediction-derived annotation candidates without modifying reference labels."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rootgraph.figures import style
from rootgraph.optimization.ownership_figures import save
from rootgraph.common import write_json
from plot_root_id_supervision import display_match
from plot_latest_trgd import PALETTE, select_axes
from plot_axis_comparison import overlay, tags
import matplotlib.pyplot as plt
from matplotlib.patches import Patch


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def difference_codes(reference, prediction, matching):
    """Describe assignment differences on known support, without treating prediction as truth."""
    supported = reference >= 0
    covered = prediction >= 0
    aligned = np.full(prediction.shape, -1, np.int32)
    for pid, rid in matching.items():
        aligned[prediction == pid] = rid
    code = np.zeros(prediction.shape, np.uint8)
    code[supported & covered & (reference == aligned)] = 1
    code[supported & covered & (reference != aligned)] = 2
    code[supported & ~covered] = 3
    code[~supported & covered] = 4
    return code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "annotations/trgd_suggestions")
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    ref_path = ROOT / "data/graph/root_ownership_reference.npz"
    ref_hash = digest(ref_path)
    reference = np.load(ref_path)
    cfg = json.loads((ROOT / "configs/supervision_visualization.json").read_text())
    x0, y0, x1, y1 = cfg["roi"]
    box = np.s_[y0:y1, x0:x1]
    style()
    fig = plt.figure(figsize=(10, 12), facecolor="white")
    fig.text(
        0.53,
        0.97,
        "Reference and TRGD-derived annotation candidates",
        ha="center",
        size=16,
        weight="bold",
    )
    titles = ["Original root-ID reference", "TRGD suggestion", "Assignment differences"]
    left, width, gap = 0.09, 0.286, 0.016
    height = width * 10 / 12 * 320 / 420
    for i, title in enumerate(titles):
        fig.text(
            left + i * (width + gap) + width / 2,
            0.927,
            title,
            ha="center",
            size=12.5,
            weight="bold",
        )
    periods = []
    colors = {1: [150, 150, 150], 2: [169, 94, 127], 3: [215, 154, 70], 4: [78, 121, 167]}
    for row, t in enumerate(cfg["periods"]):
        pred_path = ROOT / "results/association/predictions" / f"{t}_root_ids.npz"
        label_path = ROOT / "results/association/predictions" / f"{t}_labels.png"
        image_path = ROOT / "data/sequence/images" / f"{t}.png"
        pred = np.load(pred_path)["root_id"]
        truth = reference[t + "_root_id"]
        labels = np.array(Image.open(label_path))
        rgb = np.array(Image.open(image_path))
        assert pred.shape == truth.shape == labels.shape == rgb.shape[:2]
        assert pred.min() >= -1 and pred.max() < 65535
        full_matching, matches = display_match(truth, pred)
        differences = difference_codes(truth, pred, full_matching)
        np.savez_compressed(out / f"{t}_suggested_root_ids.npz", root_id=pred)
        Image.fromarray((pred.astype(np.int64) + 1).astype(np.uint16)).save(
            out / f"{t}_suggested_root_ids.png"
        )
        Image.fromarray(((labels > 0) * 255).astype(np.uint8)).save(out / f"{t}_root_mask.png")
        Image.fromarray(differences).save(out / f"{t}_assignment_differences.png")
        shutil.copyfile(label_path, out / f"{t}_temporal_labels.png")
        shutil.copyfile(image_path, out / f"{t}_RGB.png")
        local_matching, _ = display_match(truth[box], pred[box])
        selected_owner, selected = select_axes(pred[box], labels[box] > 0, local_matching, PALETTE)
        original = np.where(np.isin(truth[box], list(PALETTE)), truth[box], -1)
        domain = (original >= 0) | (selected_owner >= 0)
        local_diff = difference_codes(original, selected_owner, selected)
        diff_rgb = rgb[box].copy()
        for code, color in colors.items():
            diff_rgb[domain & (local_diff == code)] = color
        views = [
            overlay(rgb[box], original, {r: r for r in PALETTE}),
            overlay(rgb[box], selected_owner, selected),
            diff_rgb,
        ]
        bottom = 0.91 - height - row * 0.205
        fig.text(0.045, bottom + height / 2, t, ha="center", va="center", size=15, weight="bold")
        for col, tile in enumerate(views):
            ax = fig.add_axes([left + col * (width + gap), bottom, width, height])
            ax.imshow(tile, interpolation="none")
            ax.set_axis_off()
            if col == 0:
                tags(ax, original, {r: r for r in PALETTE})
            if col == 1:
                tags(ax, selected_owner, selected)
        periods.append(
            dict(
                period=t,
                shape=list(pred.shape),
                original_reference_key=t + "_root_id",
                source_prediction_sha256=digest(pred_path),
                rgb_sha256=digest(image_path),
                source_temporal_sha256=digest(label_path),
                display_mapping=matches,
                difference_counts={str(c): int((differences == c).sum()) for c in range(5)},
            )
        )
    handles = [
        Patch(facecolor=np.array(colors[c]) / 255, label=label)
        for c, label in [
            (1, "Matched support"),
            (2, "Different assignment"),
            (3, "No predicted ID"),
            (4, "Outside known reference"),
        ]
    ]
    fig.legend(
        handles=handles,
        loc="center",
        bbox_to_anchor=(0.54, 0.072),
        ncol=2,
        frameon=False,
        fontsize=11,
    )
    fig.text(
        0.54,
        0.026,
        "Prediction-derived candidates; original reference retained",
        ha="center",
        size=12,
    )
    save(fig, out, "TRGD_annotation_candidates", compression="tiff_adobe_deflate")
    write_json(
        out / "manifest.json",
        dict(
            kind="trgd_prediction_derived_annotation_candidates",
            version=1,
            position="0353-2-B3",
            periods=periods,
            visualization_roi=cfg["roi"],
            label_origin="TRGD model prediction; not an independent human reference",
            source_reference_sha256=ref_hash,
            root_id_npz_encoding="Original predicted integer root_id; -1 means unassigned.",
            root_id_png_encoding="uint16: 0 means unassigned, other values equal predicted root_id + 1.",
            binary_mask_encoding={"background": 0, "root": 255},
            temporal_encoding={"background": 0, "existing_root": 1, "new_root": 2},
            difference_encoding={
                "0": "Outside reference without predicted ID",
                "1": "Matched assignment on reference support",
                "2": "Different or unmatched assignment on reference support",
                "3": "Reference support without predicted ID",
                "4": "Predicted ID outside known reference support; not necessarily false positive",
            },
            scope="Full four-period development field candidates. Figure shows only three selected clusters per period. IDs remain period-local.",
            evaluation="Original training and evaluation reference, weights, and published metrics are unchanged. These candidates are not independent validation labels.",
        ),
    )
    assert digest(ref_path) == ref_hash


if __name__ == "__main__":
    main()
