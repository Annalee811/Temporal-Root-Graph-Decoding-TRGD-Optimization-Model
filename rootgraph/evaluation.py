"""Binary and temporal pixel metrics with explicit reference domains."""

from pathlib import Path
import numpy as np
from PIL import Image
from skimage.morphology import skeletonize
from .common import ROOT, read_csv, sequence, mask, rgb, write_json, write_csv


def binary_counts(target, prediction):
    """Count foreground TP/FP/FN/TN, excluding only the configured ignore code."""
    g = target == 255
    v = target != 128
    p = prediction.astype(bool)
    return np.array(
        [(g & p & v).sum(), (~g & p & v).sum(), (g & ~p & v).sum(), (~g & ~p & v).sum()], np.int64
    )


def binary_metrics(counts):
    tp, fp, fn, tn = map(int, counts)
    div = lambda a, b: float(a / b) if b else None
    return dict(
        TP=tp,
        FP=fp,
        FN=fn,
        TN=tn,
        Precision=div(tp, tp + fp),
        Recall=div(tp, tp + fn),
        Dice=div(2 * tp, 2 * tp + fp + fn),
        IoU=div(tp, tp + fp + fn),
        Accuracy=div(tp + tn, tp + fp + fn + tn),
    )


def temporal_confusion(target, prediction):
    """Score only reference-root pixels; retain undetected roots in a third column."""
    use = np.isin(target, [1, 2])
    y = target[use].astype("int64") - 1
    z = np.where(prediction[use] == 0, 2, prediction[use] - 1)
    return np.bincount(y * 3 + z, minlength=6).reshape(2, 3)


def temporal_metrics(matrix):
    result = {}
    class_dice = []
    for k, name in enumerate(["existing_root", "new_root"]):
        tp = int(matrix[k, k])
        fp = int(matrix[:, k].sum() - tp)
        fn = int(matrix[k].sum() - tp)
        d = binary_metrics([tp, fp, fn, 0])
        for field in ["Precision", "Recall", "Dice", "IoU"]:
            result[name + "_" + field] = d[field]
        class_dice.append(d["Dice"])
    result.update(
        macro_Dice=float(np.mean(class_dice)),
        Accuracy=float(np.trace(matrix) / matrix.sum()),
        missed_root_pixels=int(matrix[:, 2].sum()),
        evaluated_root_pixels=int(matrix.sum()),
    )
    return result


def evaluate_temporal(manifest, classification, optimization, output):
    """Evaluate both coupled controls on the identical observed reference-root support."""
    meta, frames = sequence(manifest)
    ref = Path(manifest).resolve().parent / meta.get("reference", "reference")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    matrices = {}
    period_rows = []
    for name, folder in [
        ("Temporal classifier", Path(classification)),
        ("TRGD", Path(optimization)),
    ]:
        matrix = np.zeros((2, 3), np.int64)
        for f in frames[1:]:
            t = f["period"]
            g = mask(ref / (t + "_labels.png"))
            p = mask(folder / (t + "_labels.png"))
            assert np.isin(p, [0, 1, 2]).all() and p.shape == g.shape
            m = temporal_confusion(g, p)
            matrix += m
            period_rows.append(dict(model=name, period=t, **temporal_metrics(m)))
        rows.append(dict(model=name, **temporal_metrics(matrix)))
        matrices[name] = matrix.tolist()
    write_csv(output / "metrics.csv", rows)
    write_csv(output / "per_period_metrics.csv", period_rows)
    write_json(output / "confusion.json", matrices)
    return rows


def evaluate_segmentation(manifest, output, weights=None, threads=4):
    """Reassemble every parent grid and compute ROC and skeleton-length agreement."""
    from sklearn.metrics import (
        roc_curve,
        roc_auc_score,
        r2_score,
        mean_squared_error,
        mean_absolute_error,
    )
    from .segmentation.run import load_model
    from .segmentation.inference import predict_image

    manifest = Path(manifest)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    net = load_model(weights, threads)
    counts = np.zeros(4, np.int64)
    records = []
    ys = []
    ps = []
    for row in read_csv(manifest):
        im = rgb(manifest.parent / row["image"])
        g = mask(manifest.parent / row["mask"])
        p = predict_image(net, im, 8)
        m = p >= 0.5
        cc = binary_counts(g, m)
        counts += cc
        use = g != 128
        ys.append((g[use] == 255).astype("uint8"))
        ps.append(p[use])
        records.append(
            dict(
                sample_id=row["sample_id"],
                reference_length_px=int(skeletonize(g == 255).sum()),
                predicted_length_px=int(skeletonize(m).sum()),
                **binary_metrics(cc),
            )
        )
    y = np.concatenate(ys)
    p = np.concatenate(ps)
    fpr, tpr, threshold = roc_curve(y, p)
    np.savez_compressed(output / "roc.npz", fpr=fpr, tpr=tpr, threshold=threshold)
    x = np.array([r["reference_length_px"] for r in records])
    z = np.array([r["predicted_length_px"] for r in records])
    result = dict(
        **binary_metrics(counts),
        AUC=float(roc_auc_score(y, p)),
        parent_images=len(records),
        length_R2=float(r2_score(x, z)),
        length_RMSE_px=float(np.sqrt(mean_squared_error(x, z))),
        length_MAE_px=float(mean_absolute_error(x, z)),
        evaluation_scope="development validation",
    )
    write_json(output / "metrics.json", result)
    write_csv(output / "per_image.csv", records)
    return result
