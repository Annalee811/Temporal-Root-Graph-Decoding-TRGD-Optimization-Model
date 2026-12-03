"""Train and evaluate root-fragment continuity on fixed development partitions."""

import argparse
import json
from pathlib import Path
import shutil
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rootgraph.common import write_json, write_csv, sha256
from rootgraph.optimization import continuity as ct
from rootgraph.optimization.ownership_evaluation import evaluate


def contingency(context, reference, source, splits):
    """Cache per-period contingency tables without using holdout for selection."""
    nr = 1 + max(int(reference[t + "_root_id"].max()) for t in context["periods"])
    tables = {}
    for split in splits:
        for t in context["periods"]:
            owner = np.load(source / "cache/junction/ownership" / f"{t}_axis_owner.npz")["axis"]
            domain = (
                (reference["spatial_split"] == split)
                & (reference[t + "_root_id"] >= 0)
                & (owner >= 0)
            )
            y = reference[t + "_root_id"][domain].astype(np.int64)
            p = owner[domain]
            k = len(context["snapshots"][t]["points"])
            tables[split, t] = np.bincount(y * k + p, minlength=nr * k).reshape(nr, k)
    return tables


def cluster_scores(tables, mapping, split):
    """Covered-pixel-weighted per-period B-cubed precision, recall and F1."""
    rows = []
    for t, m in mapping.items():
        table = tables[split, t]
        joined = np.zeros_like(table)
        for i in range(table.shape[1]):
            joined[:, m[i]] += table[:, i]
        n = joined.sum()
        if n == 0:
            continue
        sq = joined.astype(float) ** 2
        p = float((sq / np.maximum(joined.sum(0), 1)[None, :]).sum() / n)
        r = float((sq / np.maximum(joined.sum(1), 1)[:, None]).sum() / n)
        rows.append([n, p, r, 2 * p * r / max(p + r, 1e-12)])
    values = np.asarray(rows)
    return (values[:, 1:] * values[:, 0, None] / values[:, 0].sum()).sum(0)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--source",
        type=Path,
        required=True,
        help="TRGD prediction directory with its graph and axis cache.",
    )
    p.add_argument(
        "--reference", type=Path, default=ROOT / "data/graph/root_ownership_reference.npz"
    )
    p.add_argument("--output", type=Path, default=ROOT / "outputs/continuity")
    p.add_argument(
        "--nonlinear",
        action="store_true",
        help="Train the nonlinear association head on expanded candidates.",
    )
    p.add_argument("--model", type=Path)
    p.add_argument("--profile", type=Path)
    p.add_argument("--data", type=Path)
    args = p.parse_args()
    source, output = args.source.resolve(), args.output.resolve()
    if source == output:
        p.error("Source predictions must remain immutable; choose a separate output.")
    output.mkdir(parents=True, exist_ok=True)
    context = ct.load_context(source / "cache")
    if args.nonlinear:
        from rootgraph.optimization.association import CANDIDATE_CONFIG
        from rootgraph.optimization.ownership_refinement import score_candidates

        candidates = score_candidates(
            source / "cache",
            source / "cache/joint/joint_best.pt",
            **CANDIDATE_CONFIG,
            use_inference_cache=True,
        )
    else:
        candidates = json.loads((source / "cache/ownership_candidates.json").read_text())
    x = ct.features(context, candidates)
    target, split = ct.training_targets(context, candidates, args.reference)
    if args.nonlinear:
        from rootgraph.optimization.association import fit as fit_association

        model, curves = fit_association(x, target, split)
        write_csv(output / "association_training_curves.csv", curves)
    else:
        model = ct.fit(x, target, split)
    model["source_sha256"] = dict(
        neural_checkpoint=sha256(source / "cache/joint/joint_best.pt"),
        reference=sha256(args.reference),
    )
    model_path = args.model or output / "continuity_model.json"
    write_json(model_path, model)
    scores = ct.predict(x, model)
    data_path = args.data or output / "continuity_training.npz"
    data_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(data_path, features=x, target=target, split=split, score=scores)

    reference = dict(np.load(args.reference))
    tables = contingency(context, reference, source, [0, 1])
    identity = {t: np.arange(len(s["points"])) for t, s in context["snapshots"].items()}
    baseline = {s: cluster_scores(tables, identity, s) for s in [0, 1]}
    previous_release = json.loads((ROOT / "results/continuity/comparison.json").read_text())[
        "continuity"
    ]
    floors = (
        {s: previous_release[s]["ownership_precision"] - 0.001 for s in [0, 1]}
        if args.nonlinear
        else {s: baseline[s][0] - 0.01 for s in [0, 1]}
    )
    grid = (
        [0.98, 0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.65, 0.60, 0.55, 0.50, 0.45, 0.40, 0.35, 0.30]
        if args.nonlinear
        else [0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.65, 0.60, 0.55, 0.50]
    )
    trials = []
    best = None
    # Select one global endpoint threshold on the fixed development partitions.
    for threshold in grid:
        mapping, links = ct.mappings(context, candidates, scores, threshold)
        train, validation = [cluster_scores(tables, mapping, s) for s in [0, 1]]
        eligible = bool(train[0] >= floors[0] and validation[0] >= floors[1])
        row = dict(
            threshold=threshold,
            accepted_links=len(links),
            training_precision=float(train[0]),
            validation_precision=float(validation[0]),
            validation_recall=float(validation[1]),
            validation_B3_F1=float(validation[2]),
            eligible=eligible,
        )
        trials.append(row)
        if eligible and (best is None or validation[2] > best[0]):
            best = (validation[2], threshold, mapping, links)
    if best is None or best[0] < baseline[1][2]:
        raise RuntimeError("No continuity decoder satisfies the predefined selection rule.")
    _, threshold, mapping, links = best
    profile = dict(
        enable_identity_refinement=True,
        fragment_identity_threshold=0.95,
        fragment_max_distance=12,
        enable_continuity_refinement=True,
        continuity_model=(
            str(model_path.relative_to(ROOT))
            if model_path.is_relative_to(ROOT)
            else str(model_path)
        ),
        continuity_threshold=threshold,
    )
    write_json(args.profile or output / "decoder_profile.json", profile)
    write_csv(output / "validation_selection.csv", trials)
    # The decoder and threshold are frozen before evaluating spatial split 2.
    for t, m in mapping.items():
        src = source / "cache/junction/ownership" / f"{t}_axis_owner.npz"
        owner = np.load(src)["axis"]
        known = owner >= 0
        original = owner.copy()
        owner[known] = m[owner[known]]
        assert np.array_equal(owner < 0, original < 0)
        dest = output / "cache/junction/ownership" / src.name
        dest.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(dest, axis=owner)
        np.savez_compressed(output / f"{t}_root_ids.npz", root_id=owner)
        shutil.copy2(source / f"{t}_labels.png", output / f"{t}_labels.png")
        assert sha256(source / f"{t}_labels.png") == sha256(output / f"{t}_labels.png")
    previous = previous_release if args.nonlinear else evaluate(source, args.reference)
    current = evaluate(output, args.reference)
    write_json(output / "continuity_association.json", dict(threshold=threshold, accepted=links))
    write_json(
        output / "comparison.json",
        dict(
            baseline=previous,
            continuity=current,
            selected_threshold=threshold,
            rule=(
                "Maximum validation B3 F1 with at most 0.1 percentage point precision loss versus the preceding release on training and validation."
                if args.nonlinear
                else "Maximum validation B3 F1 on a fixed 10-threshold grid, with at most 1 percentage point precision loss in both training and validation."
            ),
            threshold_grid=grid,
            model_family=model.get("family", "logistic"),
            new_links=len(links),
            training_candidates=model["training_candidates"],
            training_positive=model["training_positive"],
            foreground_pixels_changed=0,
            semantic_pixels_changed=0,
            scope="One four-period development sequence, partial supervised ownership and shared graph context; split 2 evaluated after threshold selection, not independent tube-level testing.",
            source_sha256=dict(
                neural_checkpoint=sha256(source / "cache/joint/joint_best.pt"),
                association_model=sha256(model_path),
                reference=sha256(args.reference),
            ),
        ),
    )
    rows = []
    for name, records in [
        ("TRGD reference decoder", previous),
        ("TRGD continuity decoder", current),
    ]:
        rows.extend(
            dict(model=name, **{k: v for k, v in r.items() if k != "semantic_counts"})
            for r in records
        )
    write_csv(output / "comparison.csv", rows)
    print(
        json.dumps(
            dict(threshold=threshold, new_links=len(links), baseline=previous, continuity=current),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
