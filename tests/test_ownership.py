"""Behavioral checks for identity supervision and decoded-axis evaluation."""

import unittest
import numpy as np
import torch
from rootgraph.optimization.ownership_training import supervised_contrastive
from rootgraph.optimization.ownership_evaluation import bcubed


class OwnershipLearning(unittest.TestCase):
    def test_cluster_merging_and_fragmentation_are_distinguished(self):
        truth = np.array([0, 0, 1, 1])
        self.assertEqual(bcubed(truth, truth), (1.0, 1.0, 1.0))
        p, r, f = bcubed(truth, np.zeros(4, int))
        self.assertAlmostEqual(p, 0.5)
        self.assertAlmostEqual(r, 1.0)
        p, r, f = bcubed(truth, np.arange(4))
        self.assertAlmostEqual(p, 1.0)
        self.assertAlmostEqual(r, 0.5)

    def test_sparse_cluster_cartesian_product(self):
        result = bcubed(np.array([0, 0, 1]), np.array([0, 2, 1]))
        self.assertTrue(np.isfinite(result).all())
        self.assertAlmostEqual(result[0], 1.0)

    def test_root_identity_objective_prefers_same_root_representations(self):
        good = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]], requires_grad=True)
        ids = torch.tensor([1, 1, 2, 2])
        bad = good.detach()[[0, 2, 1, 3]]
        loss = supervised_contrastive(good, ids)
        self.assertLess(float(loss.detach()), float(supervised_contrastive(bad, ids)))
        loss.backward()
        self.assertTrue(torch.isfinite(good.grad).all())


class OwnershipDecoding(unittest.TestCase):
    def test_identity_link_preserves_background_and_semantic_pixels(self):
        import tempfile, pickle
        from pathlib import Path
        from PIL import Image
        from rootgraph.optimization.ownership_refinement import apply_links

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "axis").mkdir()
            (root / "junction/ownership").mkdir(parents=True)
            (root / "junction/full").mkdir()
            points = [np.array([[0, 0], [1, 0]]), np.array([[3, 0], [4, 0]])]
            with (root / "axis/root_axis_snapshots.pkl").open("wb") as f:
                pickle.dump({"T2": {"points": points}}, f)
            original = np.array([[0, 0, -1, 1, 1]], np.int32)
            np.savez_compressed(root / "junction/ownership/T2_axis_owner.npz", axis=original)
            path = root / "junction/full/T2_classes.png"
            Image.fromarray(np.array([[1, 1, 0, 2, 2]], np.uint8)).save(path)
            content = path.read_bytes()
            link = dict(
                period="T2",
                axis_a=0,
                axis_b=1,
                end_a=1,
                end_b=0,
                same_root_probability=0.99,
                distance_px=2.0,
                alignment=1.0,
                facing=1.0,
            )
            apply_links(root, [link], 0.95, 12)
            after = np.load(root / "junction/ownership/T2_axis_owner.npz")["axis"]
            self.assertTrue(np.array_equal(after < 0, original < 0))
            self.assertEqual(len(np.unique(after[after >= 0])), 1)
            self.assertEqual(content, path.read_bytes())


if __name__ == "__main__":
    unittest.main()
