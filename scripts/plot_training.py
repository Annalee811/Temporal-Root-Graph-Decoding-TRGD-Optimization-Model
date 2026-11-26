"""Render training objective curves from a numeric training output."""

import argparse, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rootgraph.figures import training_figure

p = argparse.ArgumentParser()
p.add_argument("curves", type=Path)
p.add_argument("--output", type=Path, required=True)
a = p.parse_args()
training_figure(a.curves, a.output)
