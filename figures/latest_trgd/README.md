# Latest TRGD: root ownership, learning and internal evaluation

[PDF](TRGD_latest_results.pdf) | [PNG](TRGD_latest_results.png) | [600-dpi TIFF](TRGD_latest_results.tiff)

## Figure caption

**Figure X. Selected root-axis extraction and ownership in the current Temporal Root Graph Decoding (TRGD) model.** **(A)** Four aligned periods (T1–T4) in the same 420 × 320-pixel region. Rows show original RGB, isolated RGB pixels of three representative predicted ownership clusters, and their colored vector centerlines with ID labels. The selected display IDs are R45, R46 and R48. They are assigned after inference by one-to-one overlap-IoU matching to stored reference IDs solely to maintain a consistent illustrative palette. They do not establish persistent cross-period tracking IDs. Selected cluster pixels are taken directly from current predicted ownership within the fixed foreground mask; their original RGB values are retained, and unselected pixels are replaced by a neutral background. Complete selected clusters within the crop are retained, including pixels outside known reference support. Other predicted clusters, including unselected fragments of the same reference root, are not shown in the extraction and ownership rows. The selection is illustrative, not a claim that three complete biological roots have been recovered. Labels identify these selected clusters; colors indicate root-axis ownership rather than new/existing-root state classes. Scale bar, 100 pixels. **(B)** Training and validation pair log loss over 100 boosting iterations of the current nonlinear root-association stage, fitted with 527 training candidate pairs (324 same-root and 203 different-root pairs). The validation loss uses 98 labeled candidate pairs. These are unweighted log losses on their respective pair sets; they are not a new end-to-end training trace of the retained ConvLSTM/GAT backbone. **(C)** Current-model B³ precision and F1 on validation and internal spatial-holdout regions. Metrics are calculated separately by period on covered reference-owned pixels and then averaged with covered-pixel weights, including F1. Reference-ownership coverage is 96.41% in validation and 97.81% in the spatial holdout. The comparison concerns two internal partitions of one repeatedly examined development sequence with shared graph context; it is not independent tube-level or longitudinal tracking validation.

## Results interpretation

The extraction and ownership rows intentionally show only three selected predicted axes, allowing their shapes and ownership labels to be inspected without marking every root. Breaks in the selected masks and centerlines remain visible. This focused illustration does not summarize all predicted fragments; the evaluation in panel C uses the full development domains rather than the selected axes.

Training pair log loss decreases from 0.6787 to 0.3483, while validation log loss decreases from 0.6830 to 0.4419. Both curves trend downward, with the validation curve flattening toward the final iterations and remaining above the training curve. This is consistent with optimization of the association classifier and a remaining generalization gap within this development sequence; it does not establish independent generalization.

Validation ownership precision is 97.17% and B³ F1 is 81.80%. The corresponding spatial-holdout values are 94.21% and 79.20%. The high precision indicates relatively pure predicted ownership clusters within the evaluated domain, while the lower F1 and spatial-holdout scores indicate unresolved fragmentation and incorrect connections. Binary foreground and new/existing-root state pixels are retained exactly, so the ownership changes do not imply improved semantic Dice or recovered missed foreground roots.

## Reproduction

```bash
export ROOTGRAPH_FONT_DIR=/path/to/times-new-roman-fonts
python scripts/plot_latest_trgd.py
```

The layout uses a 12 × 12-inch square canvas, black Times New Roman text, muted categorical root-axis colors and black/gray statistical plots. PDF text remains vector-based; PNG is 300 dpi and TIFF is 600 dpi with lossless compression. A separate [ownership-only PDF](TRGD_selected_axis_ownership.pdf) and [PNG](TRGD_selected_axis_ownership.png) show only the selected axes in a two-by-two four-period layout. Native-grid cutouts, masks, actual predicted IDs and display-label correspondence are in [selected_axes](selected_axes/README.md). Input arrays are in `results/association/predictions`; scientific measurements and the training curve are in `results/association`. The layout configuration and display-only assignment table accompany the figure.
