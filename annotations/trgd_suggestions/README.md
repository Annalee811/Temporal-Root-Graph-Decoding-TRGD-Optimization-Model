# TRGD-derived annotation candidates

[Comparison PDF](TRGD_annotation_candidates.pdf) | [PNG](TRGD_annotation_candidates.png) | [600-dpi TIFF](TRGD_annotation_candidates.tiff)

This separate annotation branch contains the current TRGD predictions for the four periods of development field `0353-2-B3`, at the full native 2541 × 1108-pixel resolution. It does not overwrite saved human supervision, change the model, retrain on its own predictions, or recalculate performance against prediction-derived labels. These are model suggestions, not independent human ground truth.

## Files

- `T*_suggested_root_ids.npz`: exact original model-owned integer IDs, with -1 for unassigned pixels.
- `T*_suggested_root_ids.png`: editable lossless 16-bit ID images. Zero is unassigned; other values equal the model's integer ID plus one. Do not convert these categorical values to RGB colors when importing labels.
- `T*_root_mask.png`: exact current binary foreground, encoded as 0 background and 255 root. This foreground is distinct from whether a pixel has an assigned root ID.
- `T*_temporal_labels.png`: unchanged two-class temporal prediction, encoded as 0 background, 1 existing root and 2 new root.
- `T*_RGB.png`: corresponding unmodified source RGB image.
- `T*_assignment_differences.png`: full-resolution categorical difference map. Codes are specified in `manifest.json`.
- `manifest.json`: source hashes, native dimensions, display-only ID associations and difference counts.

IDs are local to each period; the files do not establish persistent cross-period biological identities. Display associations are one-to-one overlap-IoU matches for comparing otherwise arbitrary cluster numbers. A difference can be caused by a prediction error, fragmentation, incomplete reference coverage, or a reference error. It does not by itself establish which source is correct.

## Comparison figure

Four rows show T1–T4. Columns show the original saved root-ID reference, the prediction-derived candidate, and assignment differences. Only the same three illustrative axes (R45, R46 and R48) are colored in this native 420 × 320-pixel crop; all backgrounds remain original RGB. Full-resolution exported candidate files include all predicted root IDs, not only the displayed clusters. Gray shows matched support, mauve shows a different assignment, ochre shows reference support without a predicted ID, and blue shows predicted support outside the selected reference. Unknown reference support must not be interpreted as background or a false positive. The underlying saved human supervision is partial graph-projected ownership, not a complete pixel-instance annotation.

The figure uses black Times New Roman text, 300-dpi PNG and lossless 600-dpi TIFF. The original evaluation labels and reported metrics remain the source for performance claims. Using these prediction-derived candidates to evaluate the same predictor would not constitute independent validation.

## Reproduction

```bash
export ROOTGRAPH_FONT_DIR=/path/to/times-new-roman-fonts
python scripts/export_trgd_suggestions.py
```

The exporter reads current arrays under `results/association/predictions` and never writes to `data/graph/root_ownership_reference.npz`.
