"""Reproduce root-ownership decoding, optional identity training, and measured comparisons."""

from pathlib import Path
import argparse, sys, json
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rootgraph.common import write_json, write_csv, sha256, read_json
from rootgraph.optimization.run import optimize
from rootgraph.optimization.ownership_evaluation import evaluate


def summarize(baseline, recommended, candidate, reference, output, candidate_checkpoint=None):
    """Compare complete decoded ownership and verify immutable semantic predictions."""
    rows = []
    directories = [Path(baseline), Path(recommended), Path(candidate)]
    names = ["TRGD", "Frozen identity decoder", "Fine-tuned identity candidate"]
    evaluations = []
    for name, folder in zip(names, directories):
        values = evaluate(folder, reference, folder / "evaluation.json")
        evaluations.append(values)
        for value in values:
            rows.append(
                dict(model=name, **{k: v for k, v in value.items() if k != "semantic_counts"})
            )
    difference = {}
    for folder, name in zip(directories[1:], names[1:]):
        difference[name] = {}
        for t in ["T1", "T2", "T3", "T4"]:
            a = np.array(Image.open(directories[0] / (t + "_labels.png")))
            b = np.array(Image.open(folder / (t + "_labels.png")))
            n = int((a != b).sum())
            assert n == 0
            difference[name][t] = n
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "ownership_comparison.csv", rows)
    import torch

    candidate_checkpoint = Path(candidate_checkpoint or ROOT / "weights/trgd_identity_candidate.pt")
    ck = torch.load(candidate_checkpoint, map_location="cpu", weights_only=True)
    profile = read_json(ROOT / "configs/ownership_release.json")
    selection = dict(
        recommended_checkpoint="weights/trgd_optimizer.pt",
        recommended_profile="configs/ownership_release.json",
        candidate_checkpoint="identity candidate",
        candidate_training_epochs=ck.get("identity_training_epochs"),
        candidate_selected_epoch=ck.get("identity_selected_epoch"),
        rule="Validation ownership B3 F1 with preserved precision and identical semantic pixels; equivalent validation results prefer the smaller frozen model.",
        confidence_threshold=profile["fragment_identity_threshold"],
        maximum_endpoint_gap_px=profile["fragment_max_distance"],
    )
    report = dict(
        models=names,
        metrics=evaluations,
        semantic_pixel_differences=difference,
        selection=selection,
        scope="One development sequence, supervised-ownership regions only; shared graph context; not independent instance or trajectory validation.",
        reference_type="Known root IDs transferred through saved supervised node ownership, with junction cores and unassigned nodes ignored.",
        source_sha256={
            str(p.relative_to(ROOT)): sha256(p)
            for p in [
                ROOT / "weights/trgd_optimizer.pt",
                ROOT / "weights/trgd_identity_candidate.pt",
                ROOT / "data/graph/root_ownership_reference.npz",
                ROOT / "configs/ownership_release.json",
            ]
        },
    )
    report["source_sha256"]["evaluated_identity_candidate"] = sha256(candidate_checkpoint)
    write_json(output / "ownership_comparison.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/ownership_reproduction")
    parser.add_argument(
        "--upstream", type=Path, help="Existing segmentation/ and classification/ directories."
    )
    parser.add_argument(
        "--train",
        action="store_true",
        help="Run the configured 100-epoch identity training and assemble a candidate.",
    )
    parser.add_argument("--skip-figures", action="store_true")
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    upstream = args.upstream.resolve() if args.upstream else out / "upstream"
    manifest = ROOT / "data/sequence/manifest.json"
    reference = ROOT / "data/graph/root_ownership_reference.npz"
    if not args.upstream:
        from rootgraph.segmentation.run import segment
        from rootgraph.temporal.run import classify

        segment(manifest, upstream / "segmentation")
        classify(manifest, upstream / "segmentation", upstream / "classification")
    from rootgraph.optimization.ownership_prepare import prepare

    prepare(
        manifest, upstream / "segmentation", upstream / "classification", reference, out / "data"
    )
    candidate = ROOT / "weights/trgd_identity_candidate.pt"
    curves = ROOT / "data/graph/ownership_training_curves.npz"
    if args.train:
        from rootgraph.optimization.ownership_training import train
        from rootgraph.optimization.ownership_release import assemble

        best = train(
            out / "data/ownership_graph.npz", out / "data/ownership_groups.json", out / "training"
        )
        candidate = assemble(
            best, ROOT / "weights/trgd_optimizer.pt", out / "identity_candidate.pt"
        )
        curves = out / "training/training_curves.npz"
    profile = ROOT / "configs/ownership_release.json"
    for name, checkpoint, config in [
        ("baseline", ROOT / "weights/trgd_optimizer.pt", None),
        ("recommended", ROOT / "weights/trgd_optimizer.pt", profile),
        ("candidate", candidate, profile),
    ]:
        optimize(
            manifest,
            upstream / "segmentation",
            upstream / "classification",
            out / name,
            checkpoint,
            config,
            out / "data",
        )
    report = summarize(
        out / "baseline",
        out / "recommended",
        out / "candidate",
        reference,
        out / "evaluation",
        candidate,
    )
    if not args.skip_figures:
        from rootgraph.optimization.ownership_figures import plot

        plot(out / "baseline", out / "recommended", report, reference, curves, out / "figures")
    print(json.dumps(report["selection"], indent=2))


if __name__ == "__main__":
    main()
