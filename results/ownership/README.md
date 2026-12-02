# TRGD root-ownership decoding

## Released configuration

The recommended configuration uses `weights/trgd_optimizer.pt` with `configs/ownership_release.json`. It retains the existing learned semantic and root-identity weights and adds explicit endpoint-constrained identity decoding. `weights/trgd_identity_candidate.pt` contains a frozen semantic decoder plus the separately fine-tuned identity branch. The candidate was trained for 100 epochs, selected at epoch 32 using validation association metrics, and is optional: it does not outperform frozen identity decoding on validation ownership.

The default pipeline remains unchanged for reproduction of the original prediction maps. Enable ownership refinement explicitly with `--decoder-config configs/ownership_release.json`. Original segmentation, temporal-classification, and TRGD weights are retained.

## Algorithm

1. Decode initial root axes through the ConvLSTM/GAT, Axis, and Junction pipeline.
2. Extract free endpoints and nearby body-node representations from the decoded paths.
3. Generate endpoint pairs within 20 native pixels; require opposing tangent alignment of at least 0.9 and mutual facing of at least 0.8.
4. Score the same-root relation using the learned graph identity and connection head. The recommended configuration accepts model scores of at least 0.95 and gaps of at most 12 native pixels.
5. Associate compatible local root IDs with an endpoint-use and cycle constraint. Disconnected portions can share an ownership ID without adding foreground pixels or modifying the RGB or two-state semantic maps.

The 0.95 value is a model-score threshold, not a demonstrated 95% biological accuracy guarantee. Root IDs in exported maps are local to each period. Equal integers across periods do not establish a tracked identity.

## Supervision and training

`data/graph/root_ownership_reference.npz` preserves known root-ID support transferred from the saved supervised graph. It contains 141 reference root IDs, four native-grid root-ID arrays, the spatial partition, and root-state keys. Unassigned nodes and original junction nodes are unknown. This support is not a newly drawn complete pixel-instance annotation.

Preparation maps references onto the current segmentation and temporal-evidence graph. A node requires reference coverage of at least 0.60 and root-ID purity of at least 0.95. Unknown or conflicting identity labels are ignored. The resulting graph has 17405 nodes, of which 10867 have known root IDs. Training uses 47437 labeled node relations, 1896 arm-pair labels and 367 fully labeled junctions. The corresponding validation counts are 4141, 178 and 30. Auxiliary root-state groups use training-partition nodes only.

The fine-tuning objective combines continuation classification, geometry-aware pairing ranking, identity discrimination with difficult nearby negatives, supervised contrastive root-ID learning, within-root representation consistency, root-state supervision, temporal consistency, and semantic distillation. Segmentation and temporal U-Net parameters remain fixed. Configuration and loss coefficients are in `configs/ownership_training.json`.

## Measured complete-decoding results

All scores below are percentages and use known reference ownership regions. B³ precision measures within-predicted-cluster identity purity; B³ recall measures how completely reference identities are grouped. Metrics are computed per period and weighted by the number of covered reference pixels. Coverage is reported separately, and no complete-instance or trajectory accuracy claim is made.

| Partition | TRGD precision | Refined precision | TRGD recall | Refined recall | TRGD B³ F1 | Refined B³ F1 |
|---|---:|---:|---:|---:|---:|---:|
| Training | 96.09221 | 96.09220 | 61.03312 | 61.29079 | 74.63931 | 74.83287 |
| Validation | 97.68328 | 97.68328 | 63.38587 | 63.57210 | 76.42925 | 76.58993 |
| Spatial holdout | 95.20932 | 95.20932 | 61.48423 | 61.53852 | 74.65363 | 74.69266 |

Validation B³ F1 increases by 0.16067 percentage points; the spatial-holdout increase is 0.03903 percentage points. Validation and spatial-holdout ownership precision are unchanged. The training precision difference is approximately -0.00001256 percentage points. The gains are small and descriptive; statistical significance and cross-minirhizotron generalization are not established.

All four two-state label maps match the baseline exactly, so the root foreground and new/existing-root classification scores are unchanged. Validation Macro Dice remains 90.85545%; spatial-holdout Macro Dice remains 89.51074%. Improvements in ownership must not be reported as improvements in semantic Dice.

Both the fine-tuned identity branch and frozen identity decoding yield the same validation ownership B³ F1 (76.58993%). The smaller frozen model is therefore recommended. The candidate does not improve spatial-holdout B³ F1 relative to the original decoder, while frozen identity decoding gives the small increase shown above. The source graph context is shared and the initialization was trained on the development sequence: these are development consistency analyses, not independent root-instance or tracking tests.

## Reproduction

Use the repository's pinned environment and Times New Roman font configuration.

```bash
python scripts/reproduce_ownership.py --output outputs/ownership_reproduction
```

This computes segmentation and temporal evidence, builds the current graph, runs all three decoders and evaluates final ownership outside the inference code. It also regenerates the publication figures. Existing upstream predictions can be supplied with `--upstream outputs/sequence` when that directory contains `segmentation/` and `classification/`.

To reproduce the 100-epoch candidate training:

```bash
python scripts/reproduce_ownership.py --train --output outputs/ownership_training_reproduction
```

Individual commands:

```bash
python -m rootgraph.cli prepare-ownership \
  --segmentation outputs/sequence/segmentation \
  --classification outputs/sequence/classification \
  --output outputs/ownership/data
python -m rootgraph.cli train-ownership \
  --dataset outputs/ownership/data/ownership_graph.npz \
  --groups outputs/ownership/data/ownership_groups.json \
  --output outputs/ownership/training --epochs 100
python -m rootgraph.cli assemble-ownership \
  --identity-checkpoint outputs/ownership/training/best.pt \
  --output outputs/ownership/identity_candidate.pt
python -m rootgraph.cli optimize \
  --manifest data/sequence/manifest.json \
  --segmentation outputs/sequence/segmentation \
  --classification outputs/sequence/classification \
  --checkpoint weights/trgd_optimizer.pt \
  --decoder-config configs/ownership_release.json \
  --output outputs/ownership/predictions
```

The optional candidate uses `--checkpoint weights/trgd_identity_candidate.pt`. Inference consumes images, upstream predictions, parameters and the decoder configuration; it never reads root-reference labels. Predictions include `T*_labels.png` and `T*_root_ids.npz`, with `root_id=-1` for background.

## Figure legends

**Figure 1. Learned root-identity decoding on a development sequence.** (A) A validation-region example from T2 of 0353-2-B3. Reference-owned portions of root 8 are shown alongside the original TRGD local IDs and refined ownership. The circled endpoint neighborhood is assigned a shared local ID after decoding. Only the selected associated portions are colored in the prediction panels; other portions of reference root 8 can remain fragmented. The RGB and foreground gap are retained, and the colors describe ownership rather than new/existing-root classes. Scale bar: 32 native pixels. (B) Known-region validation B³ precision, recall and F1 before and after identity decoding. (C) Changes in B³ F1 across training, validation and spatial-holdout partitions, with the optional fine-tuned identity candidate shown for comparison. Values are percentage-point differences, not relative percentage increases. No significance markers are used.

**Figure 2. Fine-tuned identity-branch diagnostics.** The actual 100-epoch training objective and validation arm-pair and temporal-identity average precision. The dashed line marks the selected candidate epoch (32). These curves describe the optional candidate; they must not be interpreted as evidence that retraining caused the recommended decoder's improvement. The validation comparison did not establish an additional benefit from fine-tuning.

## Files

- `ownership_comparison.json` / `.csv`: complete-decoding metrics, scope, configuration and SHA-256 checksums.
- `predictions/`: four final two-state label maps and period-local root-ownership arrays for the recommended decoder.
- `figures/ownership/`: vector PDF, 300-dpi PNG and lossless 600-dpi TIFF figures.
- `data/graph/ownership_training_curves.npz`: numerical candidate-training curves, not prior training-event files.
