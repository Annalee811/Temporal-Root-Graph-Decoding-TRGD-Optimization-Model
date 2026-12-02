"""Package a stable semantic decoder and a learned root-ownership refinement branch."""

from pathlib import Path
import torch
import numpy as np
from ..common import sha256, read_json


def assemble(identity_checkpoint, semantic_checkpoint, output):
    """Retain both trained branches explicitly; inference never consumes root labels."""
    semantic = torch.load(semantic_checkpoint, map_location="cpu", weights_only=True)
    identity = torch.load(identity_checkpoint, map_location="cpu", weights_only=True)
    result = dict(
        backbone=semantic["backbone"],
        pair=semantic["pair"],
        model_options=semantic.get("model_options", {}),
        ownership_backbone=identity["backbone"],
        ownership_pair=identity["pair"],
        ownership_model_options=identity.get("model_options", {}),
        semantic_checkpoint_sha256=sha256(semantic_checkpoint),
        identity_checkpoint_sha256=sha256(identity_checkpoint),
    )
    folder = Path(identity_checkpoint).parent
    if (folder / "selection.json").exists():
        result["identity_selected_epoch"] = read_json(folder / "selection.json")["epoch"]
    if (folder / "training_curves.npz").exists():
        result["identity_training_epochs"] = len(np.load(folder / "training_curves.npz")["values"])
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(result, output)
    return output
