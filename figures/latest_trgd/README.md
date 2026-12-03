# Latest TRGD: root ownership, learning and internal evaluation

[PDF](TRGD_latest_results.pdf) | [PNG](TRGD_latest_results.png) | [600-dpi TIFF](TRGD_latest_results.tiff)

## Figure caption

**Figure X. Root-axis ownership and internal evaluation of the current Temporal Root Graph Decoding (TRGD) model.** **(A)** Stored human root-ID reference and current TRGD predictions in the same 420 × 320-pixel region at four periods (T1–T4). Muted categorical colors encode root-axis ownership, rather than new/existing-root state classes. Vector centerlines are extracted separately within each displayed ownership cluster for visualization only; exported ownership masks are unchanged. Original RGB is retained outside the known reference-ownership domain, and pixels lacking predicted ownership remain untraced in the model row. For display only, predicted period-local clusters are matched one-to-one to reference IDs by Hungarian assignment maximizing overlap IoU within each tile. Matched clusters inherit their reference palette color; unmatched fragments receive distinct reserved colors. A fragmented reference root is not given one shared color across all its predicted fragments. Unmatched colors remain period-local, and the display does not establish persistent cross-period tracking IDs. Corner brackets in T3 locate the paired junction-detail crops below. The reference is saved root-ID supervision projected through original node ownership, excluding unassigned nodes and junction cores; it is not a complete pixel-instance annotation. Scale bar, 100 pixels. **(B)** Training and validation pair log loss over 100 boosting iterations of the current nonlinear root-association stage, fitted with 527 training candidate pairs (324 same-root and 203 different-root pairs). The validation loss uses 98 labeled candidate pairs. These are unweighted log losses on their respective pair sets; they are not a new end-to-end training trace of the retained ConvLSTM/GAT backbone. **(C)** Current-model B³ precision and F1 on validation and internal spatial-holdout regions. Metrics are calculated separately by period on covered reference-owned pixels and then averaged with covered-pixel weights, including F1. Reference-ownership coverage is 96.41% in validation and 97.81% in the spatial holdout. The comparison concerns two internal partitions of one repeatedly examined development sequence with shared graph context; it is not independent tube-level or longitudinal tracking validation.

## Results interpretation

Muted colors and vector centerlines keep numeric tags and annotation leaders off the images. The paired junction crops show local ownership changes directly. The color mapping preserves predicted fragmentation and incorrect connections rather than substituting the reference partition; it does not establish that all root ownership is correct.

Training pair log loss decreases from 0.6787 to 0.3483, while validation log loss decreases from 0.6830 to 0.4419. Both curves trend downward, with the validation curve flattening toward the final iterations and remaining above the training curve. This is consistent with optimization of the association classifier and a remaining generalization gap within this development sequence; it does not establish independent generalization.

Validation ownership precision is 97.17% and B³ F1 is 81.80%. The corresponding spatial-holdout values are 94.21% and 79.20%. The high precision indicates relatively pure predicted ownership clusters within the evaluated domain, while the lower F1 and spatial-holdout scores indicate unresolved fragmentation and incorrect connections. Binary foreground and new/existing-root state pixels are retained exactly, so the ownership changes do not imply improved semantic Dice or recovered missed foreground roots.

## Reproduction

```bash
export ROOTGRAPH_FONT_DIR=/path/to/times-new-roman-fonts
python scripts/plot_latest_trgd.py
```

The layout uses a 12 × 12-inch square canvas, black Times New Roman text, muted categorical root-axis colors and black/gray statistical plots. PDF text remains vector-based; PNG is 300 dpi and TIFF is 600 dpi with lossless compression. Input arrays are in `results/association/predictions`; scientific measurements and the training curve are in `results/association`. The layout configuration and display-only assignment table accompany the figure.
