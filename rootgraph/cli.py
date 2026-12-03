"""Command-line interfaces for alignment, segmentation, classification and TRGD."""

import argparse, json
from pathlib import Path
from .common import ROOT


def main():
    parser = argparse.ArgumentParser(description="Temporal Root Graph Decoding")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("align")
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--geometry", type=Path)
    for name in ["segment", "classify", "optimize", "pipeline"]:
        p = sub.add_parser(name)
        p.add_argument("--manifest", type=Path, required=True)
        p.add_argument("--output", type=Path, required=True)
        if name in ["classify", "optimize"]:
            p.add_argument("--segmentation", type=Path, required=True)
        if name == "optimize":
            p.add_argument("--classification", type=Path, required=True)
            p.add_argument("--checkpoint", type=Path)
            p.add_argument(
                "--decoder-config", type=Path, default=ROOT / "configs/association_release.json"
            )
            p.add_argument("--graph-cache", type=Path)
    p = sub.add_parser("evaluate-segmentation")
    p.add_argument(
        "--manifest", type=Path, default=ROOT / "data/segmentation/validation/manifest.csv"
    )
    p.add_argument("--output", type=Path, required=True)
    p = sub.add_parser("evaluate-temporal")
    p.add_argument("--manifest", type=Path, default=ROOT / "data/sequence/manifest.json")
    p.add_argument("--classification", type=Path, required=True)
    p.add_argument("--optimization", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p = sub.add_parser("train-segmentation")
    p.add_argument("--manifest", type=Path, default=ROOT / "data/segmentation/manifest.csv")
    p.add_argument(
        "--validation", type=Path, default=ROOT / "data/segmentation/validation/manifest.csv"
    )
    p.add_argument("--initial", type=Path, default=ROOT / "weights/segmentation_initial.pt")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--curves", type=Path)
    p = sub.add_parser("prepare-ownership")
    p.add_argument("--manifest", type=Path, default=ROOT / "data/sequence/manifest.json")
    p.add_argument("--segmentation", type=Path, required=True)
    p.add_argument("--classification", type=Path, required=True)
    p.add_argument(
        "--reference", type=Path, default=ROOT / "data/graph/root_ownership_reference.npz"
    )
    p.add_argument("--output", type=Path, required=True)
    p = sub.add_parser("train-ownership")
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--groups", type=Path, required=True)
    p.add_argument("--initial", type=Path, default=ROOT / "weights/trgd_optimizer.pt")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--config", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p = sub.add_parser("evaluate-ownership")
    p.add_argument("--predictions", type=Path, required=True)
    p.add_argument(
        "--reference", type=Path, default=ROOT / "data/graph/root_ownership_reference.npz"
    )
    p.add_argument("--output", type=Path, required=True)
    p = sub.add_parser("assemble-ownership")
    p.add_argument("--identity-checkpoint", type=Path, required=True)
    p.add_argument("--semantic-checkpoint", type=Path, default=ROOT / "weights/trgd_optimizer.pt")
    p.add_argument("--output", type=Path, required=True)
    p = sub.add_parser("train-classification")
    p.add_argument("--manifest", type=Path, default=ROOT / "data/sequence/manifest.json")
    p.add_argument("--pairs", type=Path, default=ROOT / "data/sequence/training_pairs.csv")
    p.add_argument("--segmentation", type=Path, required=True)
    p.add_argument("--targets", type=Path, default=ROOT / "data/sequence/training_targets")
    p.add_argument("--initial", type=Path, default=ROOT / "weights/classification_initial.pt")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--curves", type=Path)
    p = sub.add_parser("train-optimization")
    p.add_argument("--dataset", type=Path, default=ROOT / "data/graph/training_graph.npz")
    p.add_argument("--groups", type=Path, default=ROOT / "data/graph/matching_groups.json")
    p.add_argument("--initial", type=Path, default=ROOT / "weights/optimization_initial.pt")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--curves", type=Path)
    sub.add_parser("download-matching-weights")
    a = parser.parse_args()
    if a.command == "align":
        from .registration.geometry import align

        align(a.manifest, a.output, a.geometry)
    elif a.command == "segment":
        from .segmentation.run import segment

        segment(a.manifest, a.output)
    elif a.command == "classify":
        from .temporal.run import classify

        classify(a.manifest, a.segmentation, a.output)
    elif a.command == "optimize":
        from .optimization.run import optimize

        optimize(
            a.manifest,
            a.segmentation,
            a.classification,
            a.output,
            a.checkpoint,
            a.decoder_config,
            a.graph_cache,
        )
    elif a.command == "pipeline":
        from .segmentation.run import segment
        from .temporal.run import classify
        from .optimization.run import optimize

        segment(a.manifest, a.output / "segmentation")
        classify(a.manifest, a.output / "segmentation", a.output / "classification")
        optimize(
            a.manifest,
            a.output / "segmentation",
            a.output / "classification",
            a.output / "optimization",
            decoder_config=ROOT / "configs/association_release.json",
        )
    elif a.command == "evaluate-segmentation":
        from .evaluation import evaluate_segmentation

        print(json.dumps(evaluate_segmentation(a.manifest, a.output), indent=2))
    elif a.command == "evaluate-temporal":
        from .evaluation import evaluate_temporal

        print(
            json.dumps(
                evaluate_temporal(a.manifest, a.classification, a.optimization, a.output), indent=2
            )
        )
    elif a.command == "train-segmentation":
        from .segmentation.training import train

        train(a.manifest, a.validation, a.output, a.initial, a.epochs, curves=a.curves)
    elif a.command == "train-classification":
        from .temporal.training import train

        train(
            a.manifest,
            a.pairs,
            a.segmentation,
            a.targets,
            a.output,
            a.initial,
            a.epochs,
            curves=a.curves,
        )
    elif a.command == "train-optimization":
        from .optimization.training import train

        train(a.dataset, a.groups, a.output, a.initial, a.epochs, curves=a.curves)
    elif a.command == "prepare-ownership":
        from .optimization.ownership_prepare import prepare

        prepare(a.manifest, a.segmentation, a.classification, a.reference, a.output)
    elif a.command == "train-ownership":
        from .optimization.ownership_training import train

        train(a.dataset, a.groups, a.output, a.initial, a.epochs, a.config)
    elif a.command == "evaluate-ownership":
        from .optimization.ownership_evaluation import evaluate

        print(json.dumps(evaluate(a.predictions, a.reference, a.output), indent=2))
    elif a.command == "assemble-ownership":
        from .optimization.ownership_release import assemble

        assemble(a.identity_checkpoint, a.semantic_checkpoint, a.output)
    else:
        from .weights import ensure_matching_weights

        ensure_matching_weights()


if __name__ == "__main__":
    main()
