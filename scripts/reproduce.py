"""Reproduce the supplied image sequence, core metrics and publication figures."""

import argparse, sys, subprocess, json
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rootgraph.evaluation import evaluate_segmentation, evaluate_temporal
from rootgraph.figures import segmentation_figure, temporal_figure
from rootgraph.common import write_json


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, default=ROOT / "outputs/reproduction")
    p.add_argument("--prediction-root", type=Path)
    p.add_argument("--skip-figures", action="store_true")
    p.add_argument("--strict", action="store_true")
    a = p.parse_args()
    out = a.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "rootgraph.cli",
            "align",
            "--manifest",
            str(ROOT / "data/registration/manifest.json"),
            "--geometry",
            str(ROOT / "configs/registration_geometry.json"),
            "--output",
            str(out / "registration"),
        ],
        check=True,
        cwd=ROOT,
    )
    predictions = a.prediction_root.resolve() if a.prediction_root else out / "predictions"
    if not a.prediction_root:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "rootgraph.cli",
                "pipeline",
                "--manifest",
                str(ROOT / "data/sequence/manifest.json"),
                "--output",
                str(predictions),
            ],
            check=True,
            cwd=ROOT,
        )
    sm = evaluate_segmentation(
        ROOT / "data/segmentation/validation/manifest.csv", out / "segmentation"
    )
    tm = evaluate_temporal(
        ROOT / "data/sequence/manifest.json",
        predictions / "classification",
        predictions / "optimization",
        out / "temporal",
    )
    differences = {}
    for stage, suffix in [
        ("segmentation", "_mask.png"),
        ("classification", "_labels.png"),
        ("optimization", "_labels.png"),
    ]:
        differences[stage] = {}
        for t in ["T1", "T2", "T3", "T4"]:
            ref = np.array(Image.open(ROOT / "expected" / stage / (t + suffix)))
            pred = np.array(Image.open(predictions / stage / (t + suffix)))
            differences[stage][t] = int((ref != pred).sum())
    for t in ["T1", "T2"]:
        ref = np.array(Image.open(ROOT / "data/sequence/images" / (t + ".png")))
        pred = np.array(Image.open(out / "registration/images" / (t + ".png")))
        differences.setdefault("registration", {})[t] = int((ref != pred).sum())
    if a.strict:
        assert all(n == 0 for d in differences.values() for n in d.values()), differences
    write_json(
        out / "verification.json", dict(pixel_differences=differences, segmentation=sm, temporal=tm)
    )
    if not a.skip_figures:
        segmentation_figure(out / "segmentation", out / "figures")
        temporal_figure(
            ROOT / "data/sequence/manifest.json",
            predictions / "classification",
            predictions / "optimization",
            out / "temporal",
            out / "figures",
        )
    print(
        json.dumps(
            dict(
                segmentation_Dice=sm["Dice"],
                temporal_Macro_Dice=tm[1]["macro_Dice"],
                exact_pixels=all(n == 0 for d in differences.values() for n in d.values()),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
