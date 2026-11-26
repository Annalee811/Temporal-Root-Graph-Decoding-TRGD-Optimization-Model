"""Behavioral checks for semantic labels, native pixels and reproducible model assets."""

import json, sys, tempfile, unittest
from pathlib import Path
import numpy as np, torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rootgraph.common import read_csv, mask, rgb, sha256
from rootgraph.evaluation import binary_counts, binary_metrics, temporal_confusion
from rootgraph.segmentation.model import RootSegmenter
from rootgraph.temporal.model import TemporalClassifier
from rootgraph.temporal.features import features
from rootgraph.optimization.core.model import TRGDNetwork
from rootgraph.optimization.core.heads import PairHead


class DataContracts(unittest.TestCase):
    def test_spatial_groups_and_native_shapes(self):
        rows = read_csv(ROOT / "data/segmentation/manifest.csv")
        self.assertEqual(len(rows), 1240)
        train = [r for r in rows if r["split"] == "train"]
        valid = [r for r in rows if r["split"] == "val"]
        self.assertEqual((len(train), len(valid)), (1048, 192))
        self.assertFalse({r["group"] for r in train} & {r["group"] for r in valid})
        for r in rows[::97] + [rows[-1]]:
            image = rgb(ROOT / "data/segmentation" / r["image"])
            target = mask(ROOT / "data/segmentation" / r["mask"])
            self.assertEqual(image.shape, (250, 250, 3))
            self.assertEqual(target.shape, (250, 250))
            self.assertTrue(np.isin(target, [0, 128, 255]).all())

    def test_two_root_states_and_fixed_foreground(self):
        for t in ["T1", "T2", "T3", "T4"]:
            support = mask(ROOT / "expected/segmentation" / (t + "_mask.png")) > 0
            for stage in ["classification", "optimization"]:
                labels = mask(ROOT / "expected" / stage / (t + "_labels.png"))
                self.assertTrue(np.isin(labels, [0, 1, 2]).all())
                np.testing.assert_array_equal(labels > 0, support)
                if t == "T1":
                    self.assertFalse((labels == 2).any())

    def test_weight_checksums_and_architecture_shapes(self):
        registry = json.loads((ROOT / "weights/registry.json").read_text())
        for name, entry in registry["included"].items():
            self.assertEqual(sha256(ROOT / "weights" / name), entry["sha256"])
        for net, name in [
            (RootSegmenter(), "segmentation.pt"),
            (TemporalClassifier(), "temporal_classifier.pt"),
        ]:
            net.load_state_dict(
                torch.load(ROOT / "weights" / name, map_location="cpu", weights_only=True)[
                    "state_dict"
                ]
            )
        ck = torch.load(ROOT / "weights/trgd_optimizer.pt", map_location="cpu", weights_only=True)
        TRGDNetwork().load_state_dict(ck["backbone"])
        PairHead(114).load_state_dict(ck["pair"])

    def test_reference_root_domain_retains_missed_roots(self):
        target = np.array([[1, 2], [0, 255]], np.uint8)
        prediction = np.array([[0, 1], [2, 2]], np.uint8)
        matrix = temporal_confusion(target, prediction)
        self.assertEqual(matrix.sum(), 2)
        self.assertEqual(matrix[:, 2].sum(), 1)
        self.assertEqual(matrix[1, 0], 1)
        counts = binary_counts(
            np.array([[255, 0], [255, 128]], np.uint8), np.array([[True, True], [False, True]])
        )
        self.assertEqual(counts.tolist(), [1, 1, 1, 0])
        metrics = binary_metrics(counts)
        self.assertAlmostEqual(metrics["Dice"], 2 * metrics["IoU"] / (1 + metrics["IoU"]))

    def test_feature_channels_from_geometry(self):
        previous = np.zeros((256, 256), bool)
        previous[64:68, 30:200] = True
        current = previous.copy()
        current[64:150, 198:202] = True
        a = np.full((256, 256, 3), 100, np.uint8)
        f = features(a, a, previous.astype("float32"), current.astype("float32"), previous, current)
        self.assertEqual(f.shape, (256, 256, 25))
        self.assertTrue(np.isfinite(f).all())

    def test_similarity_rendering_preserves_reference_pixels(self):
        from rootgraph.registration.geometry import align

        with tempfile.TemporaryDirectory() as folder:
            align(
                ROOT / "data/registration/manifest.json",
                Path(folder),
                ROOT / "configs/registration_geometry.json",
            )
            for t in ["T1", "T2"]:
                np.testing.assert_array_equal(
                    rgb(Path(folder) / "images" / (t + ".png")),
                    rgb(ROOT / "data/sequence/images" / (t + ".png")),
                )


if __name__ == "__main__":
    unittest.main()
