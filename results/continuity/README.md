# Root continuity in TRGD

TRGD now includes a supervised fragment-association head and global endpoint matching. The released ConvLSTM/GAT parameters, binary foreground and new/existing-root state maps are retained. The new head changes period-local instance ownership, without inserting foreground pixels or substituting reference IDs during inference.

## Algorithm

Candidate continuations connect opposing decoded-axis endpoints at gaps of at most 20 pixels, with direction alignment at least 0.9 and endpoint facing at least 0.8. Nine features summarize neural same-root evidence, gap, alignment, facing, width ratio, RGB difference, embedding similarity, foreground bridge support and cross-period support difference. A regularized logistic head is fitted using 228 training candidates: 192 same-root and 36 different-root pairs. Labels require at least four known reference skeleton samples per endpoint and 95% root-ID and spatial-partition purity. Validation and spatial-holdout labels are excluded from fitting.

Inference computes these features without loading the ownership reference. Maximum-weight matching permits each physical endpoint to participate in at most one new continuation. Existing accepted links reserve their endpoints. A component-union pass rejects cyclic associations. These constraints prevent an endpoint from being assigned simultaneously to competing continuations; they do not guarantee that every accepted association is biologically correct.

The threshold is selected from a fixed grid of 0.95 to 0.50 in steps of 0.05. Selection maximizes validation B³ F1 while allowing at most one percentage point loss in ownership precision in both training and validation. The selected threshold is 0.65. The score uses balanced training weights and should not be interpreted as a calibrated population probability. The internal spatial holdout is evaluated after threshold selection.

## Measured results

- Training: precision 96.0922% → 95.5423%; recall 61.2908% → 66.6406%; B³ F1 74.8329% → 78.5060%.
- Validation: precision 97.6833% → 97.1656%; recall 63.5721% → 69.2339%; B³ F1 76.5899% → 80.7785%.
- Internal spatial holdout: precision 95.2093% → 94.7962%; recall 61.5385% → 65.4493%; B³ F1 74.6927% → 77.3844%.

The decoder accepts 254 additional associations across the four complete native-grid images, rather than operating only on the illustrated crop. This count includes associations outside known reference support and is not a count of 254 verified corrections. Each native image is 2541 × 1108 pixels. Binary foreground, temporal-state pixels and reference coverage are identical before and after continuity decoding. Consequently, semantic Dice is unchanged. All previously registered model weights retain their checksums; the additional learned parameters are in `weights/trgd_continuity.json`.

The figures show reduced fragmentation with a small loss of cluster purity. Remaining wrong connections, unresolved fragments and foreground misses are not eliminated. The reference consists of saved supervised node ownership projected onto pixels; it excludes unassigned nodes and junction cores. B³ metrics are calculated per period on covered reference pixels and then averaged with covered-pixel weights, including F1. They are not complete-root detection or tracking accuracies.

This evaluation uses one four-period development sequence with shared graph context. The spatial holdout is an internal diagnostic, not independent minirhizotron or trajectory validation. The other minirhizotron sequences have not been rerun with this release. Predicted integer IDs are period-local; they do not establish persistent cross-period tracks.

## Inference

```bash
python -m rootgraph.cli optimize \
  --manifest data/sequence/manifest.json \
  --segmentation outputs/sequence/segmentation \
  --classification outputs/sequence/classification \
  --checkpoint weights/trgd_optimizer.pt \
  --decoder-config configs/continuity_release.json \
  --output outputs/sequence/continuity
```

Supply this profile explicitly to reproduce the linear association release; the current CLI default is documented in `results/association/README.md`. The low-level Python `optimize(..., decoder_config=None)` retains its original explicit baseline behavior for reproducibility. The continuity head checks its bound neural checkpoint checksum before inference.

Outputs include unchanged two-state label maps, updated `T1_root_ids.npz` through `T4_root_ids.npz`, and accepted-association metadata in the runtime cache. The published four-period ID and state arrays are in `results/continuity/predictions`.

## Training and reproduction

First reproduce the original ownership decoder and its graph evidence:

```bash
python scripts/reproduce_ownership.py --output outputs/ownership_reproduction --skip-figures
python scripts/train_continuity.py \
  --source outputs/ownership_reproduction/recommended \
  --output outputs/continuity_reproduction
```

This refits the association head using training labels only, selects the threshold on the stated fixed grid, freezes the choice, and evaluates all three partitions. It exports the compact head, decoder profile, candidate feature arrays, selection scores, four-period ownership maps and measured comparison. A compact numerical training dataset is also supplied as `data/graph/continuity_training.npz`; `rootgraph.optimization.continuity.fit` reproduces the learned parameters from its training split.

The inference pipeline has been run end to end and its ownership arrays agree exactly with the standalone reproduction for all four periods. Tests cover endpoint exclusivity, global matching, prior endpoint reservations, cycle rejection and training-label isolation. Verification is recorded in `verification.json`.

Render the publication comparison with:

```bash
export ROOTGRAPH_FONT_DIR=/path/to/times-new-roman-fonts
python scripts/plot_continuity.py
```

The image crop is fixed at x = 865–1284, y = 650–969, matching the illustrated field. It is not used to select the model or threshold. Display matching is performed after inference, one-to-one against reference IDs; all root traces are white, and selected unmatched predicted clusters retain their local IDs in P-prefixed black tags. Reference labels do not replace predicted ownership.
