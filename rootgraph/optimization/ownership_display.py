"""Monochrome root traces with concise reference-aligned and fragment ID tags."""

import numpy as np


def trace_and_tags(rgb, reference, prediction=None, matching=None, limit=8):
    """Render only existing ownership and retain distinct fragment identifiers.

    R tags denote reference IDs, including display-matched predicted clusters.
    P tags retain the actual local ID of an unmatched predicted cluster. Missing
    predictions are left untraced rather than painted with reference ownership.
    """
    image = rgb.copy()
    support = reference >= 0
    if prediction is None:
        trace = support
        ids = reference
    else:
        trace = support & (prediction >= 0)
        ids = prediction
    image[trace] = 255
    groups = []
    for rid in np.unique(ids[trace]):
        mask = trace & (ids == rid)
        yy, xx = np.where(mask)
        aligned = prediction is None or int(rid) in (matching or {})
        label_id = int(rid) if prediction is None else (matching or {}).get(int(rid), int(rid))
        groups.append(
            dict(
                label=("R" if aligned else "P") + str(label_id),
                id=int(rid),
                aligned=aligned,
                area=len(xx),
                x=xx,
                y=yy,
            )
        )
    groups.sort(key=lambda v: (-v["area"], v["id"]))
    if prediction is None:
        selected = groups[:limit]
    else:
        unmatched = [v for v in groups if not v["aligned"]][: min(2, limit)]
        selected = unmatched + [v for v in groups if v["aligned"]][: limit - len(unmatched)]
    return image, selected


def draw_tags(ax, groups, shape, reserve_scale=False):
    """Place small black ID tags on white boxes without overlapping each other."""
    height, width = shape
    occupied = [(10, height - 65, 130, height - 5)] if reserve_scale else []
    for group in groups:
        xx, yy = group["x"], group["y"]
        j = np.argmin((xx - xx.mean()) ** 2 + (yy - yy.mean()) ** 2)
        w, h = 12 * len(group["label"]) + 8, 26
        chosen = None
        for dy in [0, -30, 30, -60, 60, -90, 90]:
            for dx in [8, -w - 8]:
                x = float(np.clip(xx[j] + dx, 5, width - w - 5))
                y = float(np.clip(yy[j] + dy, h + 3, height - 12))
                box = (x - 2, y - h, x + w, y + 3)
                if not any(
                    box[0] < b[2] and b[0] < box[2] and box[1] < b[3] and b[1] < box[3]
                    for b in occupied
                ):
                    chosen = (x, y, box)
                    break
            if chosen is not None:
                break
        if chosen is None:
            continue
        x, y, box = chosen
        occupied.append(box)
        ax.text(
            x,
            y,
            group["label"],
            fontsize=9.5,
            color="black",
            bbox=dict(facecolor="white", edgecolor="black", linewidth=0.35, pad=0.7, alpha=0.93),
        )
