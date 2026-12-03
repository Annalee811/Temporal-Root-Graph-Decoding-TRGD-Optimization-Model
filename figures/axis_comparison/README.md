# RGB-backed root-axis comparison

[Comparison PDF](TRGD_axis_comparison.pdf) | [Comparison PNG](TRGD_axis_comparison.png) | [600-dpi TIFF](TRGD_axis_comparison.tiff)

[Comprehensive PDF](TRGD_comprehensive_results.pdf) | [Comprehensive PNG](TRGD_comprehensive_results.png) | [600-dpi TIFF](TRGD_comprehensive_results.tiff)

## Figure caption

**Figure X. Selected root-axis segmentation and ownership across four acquisition periods.** Four aligned rows show T1–T4 in the same native 420 × 320-pixel region. Columns show the original RGB image, selected root-ID reference support, the selected predicted segmentation in white, and the same predicted mask colored by ownership with sparse ID labels. The background is the original RGB image in every view. Blue, green and ochre identify the reference-aligned display IDs R45, R46 and R48, respectively; they indicate root ownership rather than new/existing-root classes. Only these selected axes are overlaid; other roots remain visible as unannotated background. Scale bar, 100 pixels.

The reference column uses saved human root-ID supervision projected through its original graph-node ownership. It is not a complete independently drawn pixel-instance annotation; excluded junction nodes and unassigned pixels remain unmarked. Predicted IDs are matched one-to-one to reference IDs by overlap IoU solely for display. Selected predicted clusters are shown in full within the crop and fixed foreground, including their pixels outside known reference support. Their local numeric IDs and pixel counts are retained in `display_metadata.json`. Selected fragments are illustrative and do not establish complete biological-root recovery or persistent model tracking identities. Gaps and ownership differences remain visible without interpolation, dilation or replacement by reference pixels.

In the comprehensive figure, **(A)** is the RGB-backed comparison described above. **(B)** shows the current nonlinear association-stage training and validation pair log losses over 100 boosting iterations. These are association-classifier losses, not new end-to-end ConvLSTM/GAT training curves. **(C)** shows the current ownership precision and B³ F1 in the validation and internal spatial-holdout regions. These internal partitions belong to the same development sequence with shared graph context and are not independent tube-level validation. No model parameters, evaluation domains or metric values are changed by the display.

## Files and reproduction

`native_overlays/` contains the four 420 × 320-pixel RGB-backed views for each period before text labels are added. Nonselected pixels retain exactly the source RGB values; white and categorical-color overlays occupy only their respective selected masks. Figures contain black embedded Times New Roman text, 300-dpi PNGs and losslessly compressed 600-dpi TIFFs. The comparison canvas is 12 × 10.5 inches; the comprehensive canvas is 14 × 14 inches.

```bash
export ROOTGRAPH_FONT_DIR=/path/to/times-new-roman-fonts
python scripts/plot_axis_comparison.py
```

The script uses `data/sequence/images`, `data/graph/root_ownership_reference.npz`, `configs/supervision_visualization.json` and current arrays in `results/association/predictions`. Its diagnostics read `results/association/association_training_curves.csv` and `results/association/metrics.json` directly.
