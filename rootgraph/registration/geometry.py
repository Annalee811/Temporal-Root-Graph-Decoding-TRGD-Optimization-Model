"""Global similarity alignment and shared native-reference observation domains."""

from pathlib import Path
import json, sys
import numpy as np
import cv2
from PIL import Image
from ..common import ROOT, sequence, rgb, write_json


def estimate_similarity(source, target, confidence=0.5, threshold=3.0, device="cpu"):
    """Estimate a similarity from confidence-filtered dense RoMa correspondences."""
    import torch
    from ..weights import ensure_matching_weights

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from romatch import roma_outdoor

    paths = ensure_matching_weights()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    model = roma_outdoor(
        device=device,
        weights=torch.load(paths["roma"], map_location="cpu", weights_only=True),
        dinov2_weights=torch.load(paths["dinov2"], map_location="cpu", weights_only=True),
        coarse_res=560,
        upsample_res=864,
        symmetric=True,
        use_custom_corr=False,
    )
    with torch.inference_mode():
        warp, certainty = model.match(
            Image.fromarray(source), Image.fromarray(target), device=device
        )
    if warp.ndim == 4:
        warp, certainty = (warp[0], certainty[0])
    field = warp.float().cpu().numpy()
    score = certainty.float().cpu().numpy()
    h, w = field.shape[:2]
    mid = w // 2
    yy, xx = np.mgrid[:h:4, :mid:4]
    good = score[yy, xx] >= confidence
    a = np.stack(
        [(xx + 0.5) * source.shape[1] / mid - 0.5, (yy + 0.5) * source.shape[0] / h - 0.5], -1
    )[good]
    b = ((field[yy, xx, 2:] + 1) * [target.shape[1] / 2, target.shape[0] / 2] - 0.5)[good]
    if len(a) < 8:
        raise ValueError("Insufficient high-confidence image correspondences")
    matrix, inliers = cv2.estimateAffinePartial2D(
        a,
        b,
        method=cv2.RANSAC,
        ransacReprojThreshold=threshold,
        maxIters=10000,
        confidence=0.999,
        refineIters=10,
    )
    if matrix is None:
        raise ValueError("Similarity estimation failed")
    H = np.vstack([matrix, [0.0, 0.0, 1.0]])
    error = np.linalg.norm(a @ H[:2, :2].T + H[:2, 2] - b, axis=1)
    use = inliers[:, 0].astype(bool)
    return (
        H,
        dict(
            matches=len(a),
            inlier_fraction=float(use.mean()),
            inlier_RMSE_px=float(np.sqrt(np.mean(error[use] ** 2))),
        ),
    )


def align(manifest, output, geometry=None):
    """Render one similarity per frame and export their common reference-pixel support."""
    meta, frames = sequence(manifest)
    output = Path(output)
    folder = output / "images"
    folder.mkdir(parents=True, exist_ok=True)
    images = {f["period"]: rgb(f["path"]) for f in frames}
    first = frames[0]["period"]
    ref = images[first]
    spec = json.loads(Path(geometry).read_text()) if geometry else None
    matrices = {first: np.eye(3)}
    statistics = []
    if spec:
        matrices = {t: np.asarray(H, dtype=np.float64) for t, H in spec["transforms"].items()}
    elif meta.get("aligned", False):
        matrices = {f["period"]: np.eye(3) for f in frames}
    else:
        for previous, current in zip(frames, frames[1:]):
            H, score = estimate_similarity(images[previous["period"]], images[current["period"]])
            matrices[current["period"]] = H @ matrices[previous["period"]]
            statistics.append(dict(previous=previous["period"], current=current["period"], **score))
    crop = (
        spec.get("reference_crop", [0, 0, ref.shape[1], ref.shape[0]])
        if spec
        else [0, 0, ref.shape[1], ref.shape[0]]
    )
    x0, y0, x1, y1 = map(int, crop)
    yy, xx = np.mgrid[y0:y1, x0:x1].astype("float32")
    points = np.stack([xx, yy], -1)
    common = np.ones(points.shape[:2], bool)
    records = []
    for f in frames:
        t = f["period"]
        H = matrices[t]
        im = images[t]
        xy = (points @ H[:2, :2].T + H[:2, 2]).astype("float32")
        inside = (
            (xy[..., 0] >= 0)
            & (xy[..., 0] <= im.shape[1] - 1)
            & (xy[..., 1] >= 0)
            & (xy[..., 1] <= im.shape[0] - 1)
        )
        common &= inside
        if np.array_equal(H, np.eye(3)):
            aligned = im[y0:y1, x0:x1].copy()
        else:
            aligned = cv2.remap(
                im, xy[..., 0], xy[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT
            )
        Image.fromarray(aligned).save(folder / (t + ".png"))
        records.append(dict(period=t, image="images/" + t + ".png"))
    Image.fromarray(common.astype("uint8") * 255).save(output / "common_domain.png")
    write_json(
        output / "manifest.json",
        dict(
            position=meta["position"],
            aligned=True,
            frames=records,
            common_domain="common_domain.png",
        ),
    )
    write_json(
        output / "geometry.json",
        dict(
            reference_crop=crop,
            transforms={t: H.tolist() for t, H in matrices.items()},
            common_pixels=int(common.sum()),
            reference_pixels=int(common.size),
            pair_statistics=statistics,
        ),
    )
    return output / "manifest.json"
