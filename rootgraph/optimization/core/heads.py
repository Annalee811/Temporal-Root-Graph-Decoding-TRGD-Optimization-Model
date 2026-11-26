"""Root-arm continuation head and junction matching scores."""

import numpy as np
import torch
from torch import nn


class PairHead(nn.Module):

    def __init__(self, n):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n, 64),
            nn.LayerNorm(64),
            nn.ELU(),
            nn.Linear(64, 32),
            nn.ELU(),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        return self.net(x)[:, 0]


def group_score(group, logit, raw, geometry_weight):
    """Sum learned continuation evidence and geometric compatibility for each pairing."""
    score = []
    for opt in group["options"]:
        ids = [group["pair_indices"][str(i) + "," + str(j)] for i, j in opt]
        score.append(float(logit[ids].sum() + geometry_weight * raw[ids, 96].sum()))
    return np.array(score)


def matching_metrics(groups, logit, raw, split, geometry_weight, confidence=0):
    """Measure accepted junction assignments within one declared partition."""
    total = correct = 0
    alln = 0
    for g in groups:
        if g["split"] != split or g["target_option"] < 0:
            continue
        alln += 1
        s = group_score(g, logit, raw, geometry_weight)
        p = np.exp(s - s.max())
        p /= p.sum()
        i = int(s.argmax())
        if p[i] < confidence:
            continue
        total += 1
        correct += i == g["target_option"]
    return dict(
        correct=correct,
        accepted=total,
        available=alln,
        accuracy=correct / max(total, 1),
        coverage=total / max(alln, 1),
    )
