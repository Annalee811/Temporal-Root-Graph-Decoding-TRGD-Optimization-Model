# Selected connected root axes and lateral branches

[PDF](TRGD_selected_root_system.pdf) | [PNG](TRGD_selected_root_system.png) | [600-dpi TIFF](TRGD_selected_root_system.tiff)

## Figure caption

**Figure X. Focused illustration of the selected connected R45/R46 axes and adjacent lateral branches across four periods.** **(A)** T1–T4 in the same native 420 × 320-pixel image region. Only the curved, near-vertical left R46 axis, its connected diagonal R45 axis and selected branches are overlaid on the unchanged RGB background. The upper row shows saved reference ownership and the lower row shows current TRGD ownership. Reference IDs R45, R46, R99, R107, R106, R140 and R57 identify the image-selected axes and branches. R99, R107 and R106 become visible within the displayed region in T2. The short R140 branch is already present in T1; a small R57 fragment appears in T3. IDs are reference-aligned display names rather than persistent predicted tracking IDs. A fine branch appears beside the selected axis in T3 and T4 and is highlighted as N* in the prediction row and enlarged below. This branch has no known root-ID reference, so it is not inserted into the reference row. Other roots, including the R49 and R122 crossings and the separate right-hand R48 system, remain unmarked. Scale bar, 100 native pixels. **(B, C)** Association-stage pair log loss and internal ownership precision/B³ F1 are retained directly from the source PDF without changing their data or layout.

The source reference is partial human root-ID supervision projected through graph ownership, not a complete pixel-instance annotation. Axis and branch roles in this panel are image-based display selections, not new model predictions of biological genealogy. Root correspondence uses the stored reference IDs for illustration and does not establish persistent model track IDs. The fine branch is first visible within this displayed sequence in T3; that observation does not establish a biological birth date. No independent branch-emergence accuracy is calculated.

Predicted clusters are selected by their dominant known reference overlap with the seven configured reference IDs, together with the explicitly identified fine-branch clusters P495 (T3) and P497 (T4). Complete selected clusters are displayed within the crop, retaining gaps and incorrectly assigned pixels. Multiple raw clusters can share a reference-aligned display role; their actual local IDs are preserved in `T*_selected_ids.npz` and listed in `selection.json`. The figure therefore does not establish that TRGD has assembled every colored branch into one cluster. It does not clip predictions to the reference or fill missing root pixels.

## Reproduction

```bash
export ROOTGRAPH_FONT_DIR=/path/to/times-new-roman-fonts
python scripts/plot_root_system_focus.py
```

`configs/root_system_focus.json` specifies the region, display axes, fine-branch IDs and detail crop. `source_figure.pdf` is the supplied publication figure, preserved as the source for panels B/C. The output copies the PDF region x = 0–864 pt, y = 528–864 pt directly into the same location; no statistics are redrawn. `TRGD_selected_root_system_A.pdf` and its PNG contain panel A alone, cropped to its content region. Text remains black embedded Times New Roman. PNG is 300 dpi; TIFF is 600 dpi with lossless compression. Selected masks and raw IDs retain the native 420 × 320 grid. Model weights, original reference labels and evaluation reports are unchanged.
