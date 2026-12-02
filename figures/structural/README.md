# Structural association analysis in TRGD

## Figure 1. Root-arm continuation and cross-period identity association

**(A)** Two illustrative labeled junctions from the development label holdout (split 2), shown as native RGB crops, reference arm pairing, geometry-only pairing, and TRGD pairing. Candidate centerlines and arm indices are identical across conditions. Connected arms have the same line color; gray denotes an unpaired arm. These colors indicate local path identity and do not encode the new/existing-root semantic classes. Numbers below each overlay identify the selected arm pair. The upper example illustrates a geometry error resolved by the TRGD association score; the lower example illustrates the reverse. These examples were selected to show both types of disagreement and are not a prevalence sample. Scale bars: 32 native pixels.

**(B)** Precision–recall curves for 707 labeled arm-pair candidates (305 positive) in split 2. Geometry scores use opposing root-arm tangents. The initialized and selected TRGD networks add learned continuation logits to the same geometry term. AP denotes average precision, computed with `sklearn.metrics.average_precision_score`, rather than trapezoidal PR integration. Complete junction-assignment accuracy is evaluated separately on all 160 completely labeled junctions, without confidence-based exclusion: geometry only, 141/160 (88.125%); initialization, 139/160 (86.875%); TRGD, 142/160 (88.750%).

**(C)** Precision–recall curves for 5017 labeled cross-period candidate edges (3490 positive) from the same development graph. The geometry score is `exp(-distance_px²/800) × |tangent cosine|²`. The initialized and TRGD scores multiply this geometric compatibility by the corresponding learned identity-connection probability. Scores are evaluated before thresholding and the final Axis/Junction constraints. The horizontal dotted line in each PR panel is the positive-label prevalence.

All conditions use the same candidate graph, image context, and labels. Initialization refers to the supplied pretrained initialization, not a random network. These are association-score diagnostics, not a module ablation or a complete-trajectory accuracy benchmark. Graph nodes and context are shared across partitions, and auxiliary root-state targets have no separately recorded held-out partition. Results therefore describe a within-graph development analysis, not node-disjoint, cross-minirhizotron, or independent instance-tracking performance.

## Figure 2. Native-grid root-axis reconstruction across four periods

Matched RGB crops and the corresponding decoded axis paths from T1–T4 of 0353-2-B3. The crop is `(x0, y0, x1, y1) = (865, 650, 1285, 970)` on the native 2541×1108 grid. Axis paths come directly from the pipeline's `axis/root_axis_snapshots.pkl`. Colors and numerical identifiers are local to each period; repeated colors or numbers across periods do not establish a tracked identity. The examples illustrate reconstructed paths, without a claim of reference-verified whole-axis or trajectory accuracy. Scale bar: 100 native pixels.

## Numerical results

| Task | Model | Candidates | Positive | AP | ROC AUC |
|---|---|---:|---:|---:|---:|
| Root-arm continuation | Geometry only | 707 | 305 | 0.8988 | 0.9375 |
| Root-arm continuation | Initialization | 707 | 305 | 0.8758 | 0.9173 |
| Root-arm continuation | TRGD | 707 | 305 | 0.9091 | 0.9341 |
| Temporal identity association | Geometry only | 5017 | 3490 | 0.8972 | 0.8185 |
| Temporal identity association | Initialization | 5017 | 3490 | 0.9151 | 0.8423 |
| Temporal identity association | TRGD | 5017 | 3490 | 0.9054 | 0.8382 |

TRGD root-arm AP is 0.9091 versus 0.8988 for geometry only and 0.8758 for initialization. Cross-period association AP is 0.9054 versus 0.8972 for geometry only; initialization performs better at 0.9151. Root-arm ROC AUC does not improve over geometry (0.9341 versus 0.9375). These mixed results should not be described as uniform improvements across structural tasks.

For complete junction assignments, TRGD resolves 16 geometry errors but introduces 15 errors, a net improvement of one junction (0.625 percentage points). The paired-junction bootstrap 95% percentile interval for the difference is [-6.25, 7.50] percentage points (5000 resamples; seed 20261202). Exact McNemar p = 1.00; a statistically significant complete-pairing improvement is not established. This resampling describes the supplied junction set and does not quantify uncertainty across independent minirhizotrons.

## Reproduction

Run from the repository root after installing the pinned dependencies and setting `ROOTGRAPH_FONT_DIR`:

```bash
python scripts/plot_structural_learning.py --output outputs/structural_evaluation
```

For the four-period axis figure, generate the sequence predictions and supply the resulting snapshots:

```bash
python -m rootgraph.cli pipeline --manifest data/sequence/manifest.json --output outputs/sequence
python scripts/plot_structural_learning.py \
  --axis-cache outputs/sequence/optimization/cache/axis/root_axis_snapshots.pkl \
  --output outputs/structural_evaluation
```

The script runs actual checkpoint inference and exports both curves and complete assignment decisions. `structural_evaluation.json` records weight/data SHA-256 checksums and score definitions. `structural_examples.json` provides native coordinates for the two illustrative cases. Raster images are PNG (300 dpi) and lossless LZW TIFF (600 dpi). PDF embeds Times New Roman subsets and preserves vector curves; SVG requires Times New Roman to be installed when rendered. Images retain native sampling; export dpi does not add biological detail.

## Files

- `TRGD_structural_learning.*`: the A–C composite figure.
- `TRGD_native_root_axes.*`: the four-period qualitative axis figure.
- `structural_metrics.csv`: AP and ROC AUC for every condition.
- `junction_assignments.csv`: reference and predicted complete-junction assignments.
- `precision_recall_curves.csv`: exported plot coordinates and score thresholds.
- `native_axis_examples.csv`: visible axis IDs and crop coordinates.
- `structural_evaluation.json`: evaluation scope, paired comparisons, formulas, and input checksums.
