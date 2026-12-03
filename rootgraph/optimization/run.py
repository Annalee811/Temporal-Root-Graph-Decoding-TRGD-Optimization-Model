"""Run coupled graph decoding while retaining the exact binary root foreground."""

import os, sys, subprocess, shutil
from pathlib import Path
import numpy as np
from PIL import Image
from ..common import sequence, rgb, mask, read_json, save_labels, save_overlay, write_json, sha256


def optimize(
    manifest,
    segmentation,
    classification,
    output,
    checkpoint=None,
    decoder_config=None,
    graph_cache=None,
):
    """Build one sequence graph and apply all neural and structural constraints."""
    meta, frames = sequence(manifest)
    segmentation = Path(segmentation)
    classification = Path(classification)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    work = output / "cache"
    work.mkdir(exist_ok=True)
    periods = [f["period"] for f in frames]
    os.environ["ROOTGRAPH_WORK"] = str(work.resolve())
    os.environ["ROOTGRAPH_PERIODS"] = ",".join(periods)
    bindings = {f["period"]: f for f in read_json(segmentation / "inputs.json")["frames"]}
    for f in frames:
        assert bindings[f["period"]]["RGB_SHA256"] == f["sha256"]
    from .graph import build

    if graph_cache is None:
        build(meta["position"], frames, segmentation, classification, work)
    else:
        source = Path(graph_cache)
        for f in frames:
            t = f["period"]
            assert sha256(source / "base/data/upper" / (t + "_RGB.png")) == f["sha256"]
            assert np.array_equal(
                mask(source / "base/foreground_masks" / (t + "_root_mask.png")),
                mask(segmentation / (t + "_mask.png")),
            )
            assert np.array_equal(
                mask(source / "local/full" / (t + "_classes.png")),
                mask(classification / "evidence" / (t + "_anchor.png")),
            )
        for name in [
            "base/data/upper",
            "base/foreground_masks",
            "base/prior/full",
            "local/full",
            "local/data/graph",
        ]:
            target = work / name
            target.mkdir(parents=True, exist_ok=True)
            for file in (source / name).iterdir():
                if file.is_file():
                    dest = target / file.name
                    if not dest.exists():
                        os.link(file, dest)
        for name in ["raw_graph.npz", "graph_metadata.json", "joint/data/topology.pkl"]:
            target = work / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source / name, target)
        shutil.copy2(source / "joint/joint_best.pt", work / "joint/joint_best.pt")
    if checkpoint is not None:
        shutil.copy2(checkpoint, work / "joint/joint_best.pt")
    environment = os.environ.copy()
    environment.pop("ROOTGRAPH_DECODER_CONFIG", None)
    if decoder_config is not None:
        environment["ROOTGRAPH_DECODER_CONFIG"] = str(Path(decoder_config).resolve())
    subprocess.run(
        [sys.executable, "-m", "rootgraph.optimization.forward", "--work", str(work)],
        check=True,
        env=environment,
    )
    profile = read_json(decoder_config) if decoder_config is not None else {}
    if profile.get("enable_continuity_refinement", False) and not profile.get(
        "enable_identity_refinement", False
    ):
        raise ValueError("Continuity decoding requires the coupled identity-refinement stage.")
    if profile.get("enable_identity_refinement", False):
        from .ownership_refinement import refine

        refine(work, work / "joint/joint_best.pt", profile)
    if profile.get("enable_continuity_refinement", False):
        from .continuity import refine as refine_continuity

        model_path = Path(profile["continuity_model"])
        if not model_path.is_absolute():
            from ..common import ROOT

            model_path = ROOT / model_path
        refine_continuity(work, model_path, profile["continuity_threshold"])
    records = []
    for i, f in enumerate(frames):
        t = f["period"]
        gate = mask(segmentation / (t + "_mask.png")) > 0
        states = mask(work / "junction/full" / (t + "_classes.png"))
        assert np.array_equal(states > 0, gate)
        labels = np.where(gate, np.where(states == 2, 2, 1), 0).astype("uint8")
        assert i or not (labels == 2).any()
        save_labels(output / (t + "_labels.png"), labels)
        if profile.get("enable_identity_refinement", False) or profile.get(
            "enable_continuity_refinement", False
        ):
            ids = np.load(work / "junction/ownership" / (t + "_axis_owner.npz"))["axis"]
            np.savez_compressed(output / (t + "_root_ids.npz"), root_id=ids)
        save_overlay(output / (t + "_overlay.png"), rgb(f["path"]), labels, i == 0)
        records.append(
            dict(
                period=t,
                root_pixels=int(gate.sum()),
                existing_root_pixels=int((labels == 1).sum()),
                new_root_pixels=int((labels == 2).sum()),
                foreground_difference_pixels=0,
            )
        )
    write_json(
        output / "summary.json",
        dict(
            position=meta["position"],
            classes={"0": "background", "1": "existing_root", "2": "new_root"},
            frames=records,
        ),
    )
    return records
