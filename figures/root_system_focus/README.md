# Four selected root IDs across time

[Panel A PDF](TRGD_selected_root_system_A.pdf) | [Panel A PNG](TRGD_selected_root_system_A.png) | [Complete PDF](TRGD_selected_root_system.pdf) | [600-dpi TIFF](TRGD_selected_root_system.tiff)

## Figure caption

**Figure X. Ownership of four selected root axes across four periods.** **(A)** T1–T4 in the same native 420 × 320-pixel region. Only R46, R45, R99 and R140 are overlaid and labeled on the unchanged RGB background. The upper row shows saved reference ownership and the lower row shows current TRGD ownership. Colors are consistent across periods. R99 has no reference support in the T1 crop and is therefore not drawn there. Other roots remain visible as unannotated background; no other root-ID overlays, detail boxes or magnified branches are included. Scale bar, 100 native pixels. **(B, C)** Association-stage pair log loss and internal ownership precision/B³ F1 are retained directly from the source PDF without changing their data or layout.

The reference is partial human root-ID supervision projected through graph ownership, not a complete pixel-instance annotation. Display correspondence uses stored reference IDs and does not establish persistent model tracking identities or biological parent-child relationships. Predicted clusters are selected by their dominant known reference overlap with the four configured IDs. Complete selected clusters are displayed within the crop, retaining gaps and incorrectly assigned pixels. Multiple raw clusters can share a reference-aligned display ID; actual local IDs remain in `T*_selected_ids.npz` and `selection.json`. Predictions are not clipped to reference support, and missing foreground pixels are not filled.

## Reproduction

```bash
export ROOTGRAPH_FONT_DIR=/path/to/times-new-roman-fonts
python scripts/plot_root_system_focus.py
```

`configs/root_system_focus.json` specifies the region and the four display IDs. `source_figure.pdf` is the supplied publication figure, preserved as the source for panels B/C. The output copies x = 0–864 pt, y = 528–864 pt directly into the same location; statistics are not redrawn. `TRGD_selected_root_system_A.pdf` and its PNG contain panel A alone. Text remains black embedded Times New Roman. PNG is 300 dpi; TIFF is 600 dpi with lossless compression. Masks and raw IDs retain the native 420 × 320 grid. Model weights, original reference labels and evaluation reports are unchanged.
