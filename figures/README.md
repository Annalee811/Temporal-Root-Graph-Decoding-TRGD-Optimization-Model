# Reproducible figures

## Selected root-axis comparison

The [RGB-backed four-period comparison](axis_comparison/README.md) displays original images, selected reference ownership, white selected segmentation masks and labeled TRGD ownership. The comprehensive square version includes current association-stage training curves and internal precision/F1 evaluation. Reproduce with `python scripts/plot_axis_comparison.py` after setting `ROOTGRAPH_FONT_DIR`.

## Root/background segmentation

`segmentation_evaluation.pdf` shows pixel ROC, foreground operating-point metrics, parent-image skeleton-length agreement and the row-normalized confusion matrix. Evaluation uses 48 parent grids; each grid is reconstructed from native250 windows before scoring.

## Temporal root classification and TRGD

`temporal_evaluation.pdf` shows two-class temporal performance, a whole-process inference ablation, new-root precision/recall trade-offs and matched four-period image crops. Gold denotes new roots and blue denotes existing roots. White root overlays at the first observation define the display baseline. The scale bar is 100 native pixels.

The classifier and TRGD share exactly the same binary root support. The scoring domain consists of 468203 reference-root pixels in the observed evaluation periods. Both conditions retain 17438 missed reference-root pixels. The figures describe development-sequence performance.

Generate both figures from actual inference:

```bash
python scripts/reproduce.py --output outputs/reproduction --strict
```
