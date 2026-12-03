# Root-ID supervision and TRGD learning

[PDF](TRGD_root_ID_supervision.pdf) | [PNG](TRGD_root_ID_supervision.png) | [600-dpi TIFF](TRGD_root_ID_supervision.tiff)

## Figure caption

**Figure X. Reference-owned root identity and supervised learning of Temporal Root Graph Decoding (TRGD).** **(A)** The same 420 × 320-pixel region of an aligned minirhizotron sequence at four periods (T1–T4), at native-grid coordinates x = 865–1284 and y = 650–969. The upper row shows stored human root-ID supervision; the lower row shows ownership partitions from the released TRGD model with identity decoding. Both rows are restricted to the same reference-owned pixel support, with the original RGB image retained elsewhere. All root traces are white; selected black ID tags indicate ownership. For display only, predicted period-local clusters are matched one-to-one to reference IDs by Hungarian assignment maximizing overlap IoU within each displayed tile. R-prefixed tags indicate reference IDs or their one-to-one display-aligned predicted clusters. P-prefixed tags retain the actual local IDs of selected unmatched predicted fragments. Distinct predicted clusters retain distinct identifiers. Reference-supported pixels without predicted ownership remain untraced, and matched clusters retain any misassigned reference pixels. The stored reference is projected through its original supervised node ownership, excluding junction cores and unassigned nodes; it is not a complete pixel-instance annotation. Scale bar, 100 pixels. **(B)** The measured 100-epoch training trajectory associated with the released neural parameters, showing the total training objective and same-root continuation binary cross-entropy (BCE). The selected checkpoint is epoch 78. **(C)** Precision–recall curves for same-root relation scores on labeled validation edges in the current development graph, stratified into within-period and cross-period relations. Solid lines combine learned continuation probabilities with geometric compatibility; dashed lines show geometric compatibility alone. Average precision (AP) is computed from all labeled validation edges in each stratum, not from the displayed image crop. There are 1,674 within-period edges (990 positives) and 2,467 cross-period edges (1,824 positives). All panels use one four-period development sequence with shared graph context; these analyses do not establish independent root-instance or longitudinal tracking accuracy.

## Results interpretation

The current prediction row uses `configs/continuity_release.json`, including the supervised continuity association head. Panels B and C describe the retained neural backbone and its relation scores; they are not a training curve or validation analysis of the additional logistic head. The [continuity comparison](../continuity/README.md) reports the measured effect of complete continuity decoding.

The image comparison reveals retained root structures as well as remaining fragment splits, unmatched clusters, and pixels lacking predicted ownership. The display mapping aligns R-prefixed tags for inspection but does not modify the original predictions or infer a persistent cross-period root ID. The crop is illustrative and includes development supervision; it is not an independent evaluation sample.

Across 100 training epochs, the total training objective decreased from 0.9316 to 0.3442, and continuation BCE decreased from 0.5451 to 0.1926. These changes document optimization of the neural objective. A decreasing training loss alone does not demonstrate generalization. The trace belongs to the released neural checkpoint, whose backbone and pair-head tensors were verified against the supplied training checkpoint. The current identity decoder retains these neural parameters; this panel does not represent a new fine-tuning run.

Within-period validation AP increased from 0.7971 for geometry to 0.8407 for the learned score, an absolute difference of 0.0436. Cross-period AP changed from 0.9339 to 0.9353, an absolute difference of 0.0015. Thus, the measured additional discrimination is clearer for within-period relations, whereas cross-period performance is close to the geometric comparator. AP is a relation-ranking metric, not a percentage of correctly tracked complete roots. Edges share spatial and graph context, so these observations should not be presented as independent tube-level validation or evidence of statistical significance.

## Reproduction

Install the pinned project dependencies and provide licensed Times New Roman fonts:

```bash
export ROOTGRAPH_FONT_DIR=/path/to/times-new-roman-fonts
python scripts/plot_root_id_supervision.py
```

This renders the figure from published reference maps, predicted root-ID maps, the measured training trace, and validation score arrays. No retraining is required for figure reproduction. The image crop and display parameters are in `configs/supervision_visualization.json`; per-period display assignments and support counts accompany the figure. Original ID predictions remain unchanged.

To regenerate inference and the validation score export:

```bash
python scripts/reproduce_ownership.py --output outputs/ownership_reproduction --skip-figures
python scripts/train_continuity.py \
  --source outputs/ownership_reproduction/recommended \
  --output outputs/continuity_reproduction
python scripts/plot_root_id_supervision.py \
  --graph outputs/ownership_reproduction/data/ownership_graph.npz \
  --inference outputs/ownership_reproduction/recommended/cache/joint/joint_inference.npz \
  --predictions outputs/continuity_reproduction
```

The score export checks graph node and edge ordering against the inference cache before evaluating reference labels. Source checksums are in `data/graph/root_identity_validation_scores.json`. The original-reference provenance and coverage limitations are recorded in `data/graph/root_ownership_reference.json`. AP uses `sklearn.metrics.average_precision_score`, rather than trapezoidal integration of the PR curve.

The PDF embeds Times New Roman text; the PNG is 300 dpi and the LZW-compressed TIFF is 600 dpi. The square canvas is 12 × 12 inches. Font size should be checked at the journal's final reproduction size.
