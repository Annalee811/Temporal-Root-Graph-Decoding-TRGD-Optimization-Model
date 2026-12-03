"""Replace panel A with four selected root IDs; retain source B/C."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import fitz
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rootgraph.figures import style
import matplotlib.pyplot as plt
from matplotlib.patches import Patch


def selected_prediction(truth, prediction, roles):
    """Select raw clusters by dominant known reference overlap, without clipping pixels."""
    mapping = {}
    for pid in np.unique(prediction[prediction >= 0]):
        ids, counts = np.unique(truth[(prediction == pid) & (truth >= 0)], return_counts=True)
        if len(ids):
            rid = int(ids[np.argmax(counts)])
            if str(rid) in roles and counts.max() / counts.sum() > 0.5:
                mapping[int(pid)] = str(rid)
    return mapping


def tile(rgb, labels, mapping, cfg):
    """Overlay only the selected original categorical pixels on unchanged RGB."""
    out = rgb.copy()
    for pid, role in mapping.items():
        color = cfg["display_axes"][role]["color"]
        out[labels == pid] = color
    return out


def label_axes(ax, labels, mapping, cfg):
    """Add sparse reference-aligned ID labels beside selected axes."""
    for role in cfg["display_axes"]:
        group = [pid for pid, r in mapping.items() if r == role]
        yy, xx = np.where(np.isin(labels, group))
        if not len(xx):
            continue
        if role == "46":
            k = np.argmin((yy - 130) ** 2)
            offset = (-46, -6)
        elif role == "45":
            k = np.argmin((yy - 125) ** 2)
            offset = (10, -4)
        elif role == "99":
            k = np.argmin((yy - 110) ** 2)
            offset = (-20, -18)
        elif role == "140":
            k = np.argmin((yy - 290) ** 2)
            offset = (-55, -18)
        else:
            k = np.argmin(yy)
            offset = (18, -15)
        text = cfg["display_axes"][role]["label"]
        ax.text(
            np.clip(xx[k] + offset[0], 6, 375),
            np.clip(yy[k] + offset[1], 15, 300),
            text,
            color="black",
            size=9.5,
            bbox=dict(facecolor="white", alpha=0.95, edgecolor="none", pad=0.6),
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--source", type=Path, default=ROOT / "figures/root_system_focus/source_figure.pdf"
    )
    p.add_argument("--output", type=Path, default=ROOT / "figures/root_system_focus")
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((ROOT / "configs/root_system_focus.json").read_text())
    x0, y0, x1, y1 = cfg["roi"]
    box = np.s_[y0:y1, x0:x1]
    ref = np.load(ROOT / "data/graph/root_ownership_reference.npz")
    style()
    fig = plt.figure(figsize=(12, 12), facecolor="white")
    fig.text(0.025, 0.974, "A", size=20, weight="bold")
    fig.text(
        0.54, 0.974, "Selected root-axis ownership across time", ha="center", size=17, weight="bold"
    )
    left, width, gap = 0.13, 0.207, 0.014
    height = width * 320 / 420
    records = []
    for col, t in enumerate(cfg["periods"]):
        rgb = np.array(Image.open(ROOT / "data/sequence/images" / f"{t}.png"))[box]
        truth = ref[t + "_root_id"][box]
        pred = np.load(ROOT / "results/association/predictions" / f"{t}_root_ids.npz")["root_id"][
            box
        ]
        foreground = (
            np.array(Image.open(ROOT / "results/association/predictions" / f"{t}_labels.png"))[box]
            > 0
        )
        pred = np.where(foreground, pred, -1)
        mapping = selected_prediction(truth, pred, cfg["display_axes"])
        reference = {int(k): k for k in cfg["display_axes"]}
        for row, (labels, selected, name) in enumerate(
            [(truth, reference, "Reference"), (pred, mapping, "TRGD")]
        ):
            bottom = 0.928 - height - row * 0.23
            ax = fig.add_axes([left + col * (width + gap), bottom, width, height])
            view = tile(rgb, labels, selected, cfg)
            ax.imshow(view, interpolation="none")
            ax.set_axis_off()
            label_axes(ax, labels, selected, cfg)
            if row == 0:
                ax.set_title(t, size=16, pad=8)
            if col == 0:
                fig.text(
                    0.067,
                    bottom + height / 2,
                    name,
                    size=14,
                    weight="bold",
                    ha="center",
                    va="center",
                )
            if row == 0 and col == 0:
                ax.plot([18, 118], [294, 294], color="white", lw=2)
                ax.text(
                    68,
                    278,
                    "100 px",
                    ha="center",
                    size=10,
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.5),
                )
            if row == 1:
                mask = np.isin(pred, list(mapping))
                Image.fromarray((mask * 255).astype(np.uint8)).save(
                    args.output / f"{t}_selected_mask.png"
                )
                np.savez_compressed(
                    args.output / f"{t}_selected_ids.npz", root_id=np.where(mask, pred, -1)
                )
        records.append(
            dict(
                period=t,
                predicted_clusters=[
                    dict(local_id=pid, display_role=role, pixels=int((pred == pid).sum()))
                    for pid, role in mapping.items()
                ],
            )
        )
    handles = [
        Patch(
            facecolor=np.array(v["color"]) / 255,
            label=v["label"],
        )
        for k, v in cfg["display_axes"].items()
    ]
    fig.legend(
        handles=handles,
        loc="center",
        bbox_to_anchor=(0.54, 0.452),
        frameon=False,
        ncol=4,
        fontsize=13,
    )
    a_pdf = args.output / "panel_A.pdf"
    fig.savefig(a_pdf, dpi=600, facecolor="white")
    plt.close(fig)
    a = fitz.open(a_pdf)
    source = fitz.open(args.source)
    assert len(source) == 1 and source[0].rect == fitz.Rect(0, 0, 864, 864)
    output = fitz.open()
    page = output.new_page(width=864, height=864)
    cut = 528
    top = fitz.Rect(0, 0, 864, cut)
    bottom = fitz.Rect(0, cut, 864, 864)
    page.show_pdf_page(top, a, 0, clip=top)
    page.show_pdf_page(bottom, source, 0, clip=bottom)
    only_a = fitz.open()
    a_page = only_a.new_page(width=864, height=cut)
    a_page.show_pdf_page(top, a, 0, clip=top)
    only_a.save(args.output / "TRGD_selected_root_system_A.pdf", garbage=4, deflate=True)
    a_page.get_pixmap(dpi=300, alpha=False).save(args.output / "TRGD_selected_root_system_A.png")
    pdf = args.output / "TRGD_selected_root_system.pdf"
    output.save(pdf, garbage=4, deflate=True)
    for dpi, ext in [(300, "png"), (600, "tiff")]:
        pix = page.get_pixmap(dpi=dpi, alpha=False)
        im = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        kw = {"compression": "tiff_adobe_deflate"} if ext == "tiff" else {}
        im.save(args.output / f"TRGD_selected_root_system.{ext}", dpi=(dpi, dpi), **kw)
    metadata = dict(
        config=cfg,
        selections=records,
        source_pdf_sha256=hashlib.sha256(args.source.read_bytes()).hexdigest(),
        unchanged_pdf_region=[0, cut, 864, 864],
        selection="Complete predicted clusters chosen by dominant known reference overlap with R46, R45, R99 and R140 only. Display correspondence does not establish biological genealogy or persistent predicted tracking IDs. No reference or model labels changed.",
        reference="Saved partial graph-projected human root-ID support.",
    )
    (args.output / "selection.json").write_text(json.dumps(metadata, indent=2) + "\n")
    a.close()
    a_pdf.unlink()


if __name__ == "__main__":
    main()
