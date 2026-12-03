# Selected predicted root axes

Only three representative predicted ownership clusters per period are extracted. R45, R46 and R48 are reference-aligned display labels selected consistently in the fixed region; the underlying predicted IDs remain period-local. Their correspondence and pixel counts are in `selected_axis_labels.csv`.

- `T*_extracted_axes.png`: original RGB values within the selected predicted clusters, with a neutral RGB (247, 247, 247) background elsewhere.
- `T*_selected_mask.png`: 255 for selected predicted foreground pixels and 0 elsewhere.
- `T*_selected_ids.npz`: original predicted integer IDs on selected pixels, with -1 elsewhere.

All arrays retain the native 420 × 320-pixel crop at x = 865–1284, y = 650–969. The selected pixels are a subset of the existing predicted foreground; no root pixels are added, interpolated across gaps or substituted from the reference. The published model parameters and evaluation values are unchanged.

This is an illustrative subset. Unselected predicted clusters, including additional fragments belonging to a reference root, are omitted. It is not an exhaustive root annotation or evidence that each reference root is completely recovered. The full current ownership arrays remain in `results/association/predictions`.

The separate `TRGD_selected_axis_ownership.pdf/png/tiff` in the parent directory shows only the four-period selected axes, with muted ownership colors and sparse black ID labels. Colors indicate instance ownership, not new/existing-root classes.
