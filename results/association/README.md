# Current TRGD nonlinear root association

The released ConvLSTM/GAT checkpoint supplies frozen neural graph evidence. A nonlinear association scorer learns continuation decisions for curved roots and short root-axis fragments, followed by globally exclusive endpoint matching and cycle rejection. Its parameters are `weights/trgd_association.json`, and the coupled inference profile is `configs/association_release.json`.

## Training and model scope

Candidate generation admits endpoints separated by at most 32 pixels, with opposed-direction alignment of at least 0.5, facing of at least 0.25, and at least six samples per decoded axis. All candidate generation and inference features are reference-free. Nine descriptors summarize neural connection evidence, gap, direction, facing, width, appearance, embedding similarity, foreground support and temporal support difference.

The association stage fits 100 shallow histogram-gradient-boosting iterations using training root-ID supervision only. The 527 labeled training candidates comprise 324 same-root and 203 different-root examples. The validation candidate set contains 98 examples (59 same-root and 39 different-root). Validation and spatial-holdout labels do not enter estimator fitting or automatic early stopping. The scorer has seven maximum leaf nodes per tree, at least 15 samples per leaf, learning rate 0.05 and L2 regularization 10. Its balanced-class score is not a calibrated population probability.

The threshold is selected on development validation by complete-ownership B³ F1 subject to training and validation precision floors. The threshold is 0.85. The numeric tree representation is exported as JSON and verified against scikit-learn predictions to within 1e-12 on every candidate. The pinned scikit-learn version is 1.8.0. This format does not require deserializing estimator pickle files during inference.

## Current measurements

- Validation: B³ precision 97.1655%, B³ F1 81.7957%, reference-ownership coverage 96.4123%.
- Internal spatial holdout: B³ precision 94.2122%, B³ F1 79.2009%, reference-ownership coverage 97.8093%.
- Training pair log loss: 0.678669 at iteration 1 and 0.348272 at iteration 100.
- Validation pair log loss: 0.683044 at iteration 1 and 0.441924 at iteration 100.

The current decode accepts 370 fragment associations across four complete 2541 × 1108-pixel images. Some associations lie outside known reference support; this is not a count of independently verified corrections. The original neural weights and all two-state semantic pixels are retained. Foreground coverage is unchanged. Remaining wrong joins, unresolved fragments and foreground misses are not eliminated.

All data belong to one repeatedly inspected development sequence with shared graph context. Spatial split 2 is excluded from the current fitting and threshold selection but remains an internal diagnostic, not an independent test sequence. Other tubes have not been rerun with this release. Integer ownership IDs are period-local. The publication figure selects three illustrative predicted clusters per period and uses reference-aligned display IDs after inference. Unselected clusters and fragments are omitted from that illustration but remain in the published full prediction arrays. The display does not demonstrate complete-root recovery or persistent cross-period tracking.

## Inference and reproduction

```bash
python -m rootgraph.cli optimize \
  --manifest data/sequence/manifest.json \
  --segmentation outputs/sequence/segmentation \
  --classification outputs/sequence/classification \
  --checkpoint weights/trgd_optimizer.pt \
  --decoder-config configs/association_release.json \
  --output outputs/sequence/association
```

To regenerate the association scorer and the training/validation curve:

```bash
python scripts/reproduce_ownership.py --output outputs/ownership_reproduction --skip-figures
python scripts/train_continuity.py --nonlinear \
  --source outputs/ownership_reproduction/recommended \
  --output outputs/association_reproduction
```

The compact training features and fixed partitions are supplied in `data/graph/association_training.npz`; `rootgraph.optimization.association.fit` refits the released scorer. The threshold-selection precision floors derive from the fixed development calibration report supplied in `results/continuity/comparison.json`. Runtime evaluation remains comprehensive, while the current publication figure reports precision and F1 only.

The default `optimize` and `pipeline` CLI commands use this coupled profile. Low-level baseline reproduction remains explicit. Four-period ID and semantic maps are in `predictions`; the original upstream weights remain checksum-verified. All current ownership maps have been verified against an end-to-end inference run. Render the current publication figure with `python scripts/plot_latest_trgd.py`.
