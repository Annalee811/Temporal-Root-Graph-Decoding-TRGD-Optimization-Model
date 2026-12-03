"""Behavioral checks for global root-continuation constraints and split isolation."""

import unittest
import numpy as np
from rootgraph.optimization.continuity import match_period, fit, predict, FEATURES


def edge(a, ea, b, eb):
    return dict(period="T2", axis_a=a, end_a=ea, axis_b=b, end_b=eb, alignment=1.0)


class RootContinuity(unittest.TestCase):
    def test_global_matching_outperforms_a_conflicting_greedy_join(self):
        candidates = [edge(0, 1, 1, 0), edge(0, 1, 2, 0), edge(1, 0, 3, 1)]
        mapping, accepted = match_period(4, "T2", candidates, [0.9, 0.8, 0.8], 0.5, {})
        self.assertEqual(len(accepted), 2)
        endpoints = [(v[f"axis_{s}"], v[f"end_{s}"]) for v in accepted for s in ["a", "b"]]
        self.assertEqual(len(endpoints), len(set(endpoints)))
        self.assertEqual(mapping[0], mapping[2])
        self.assertEqual(mapping[1], mapping[3])
        self.assertNotEqual(mapping[0], mapping[1])

    def test_prior_join_reserves_its_endpoints(self):
        previous = edge(0, 1, 1, 0)
        prior = dict(groups={"T2": {"0": [0, 1], "2": [2]}}, accepted=[previous])
        mapping, accepted = match_period(3, "T2", [edge(0, 1, 2, 0)], [0.999], 0.5, prior)
        self.assertFalse(accepted)
        self.assertEqual(mapping[0], mapping[1])
        self.assertNotEqual(mapping[0], mapping[2])

    def test_repeated_root_connection_does_not_create_a_cycle(self):
        candidates = [edge(0, 1, 1, 0), edge(1, 1, 2, 0), edge(2, 1, 0, 0)]
        mapping, accepted = match_period(3, "T2", candidates, [0.9, 0.85, 0.8], 0.5, {})
        self.assertEqual(len(accepted), 2)
        self.assertEqual(len(np.unique(mapping)), 1)

    def test_validation_and_holdout_labels_cannot_change_fitted_parameters(self):
        rng = np.random.default_rng(16)
        x = rng.normal(size=(40, len(FEATURES)))
        y = (x[:, 0] > 0).astype(int)
        split = np.r_[np.zeros(24, int), np.ones(8, int), np.full(8, 2)]
        a = fit(x, y, split)
        y[split != 0] = 1 - y[split != 0]
        b = fit(x, y, split)
        self.assertEqual(a, b)
        np.testing.assert_array_equal(predict(x, a), predict(x, b))

    def test_nonlinear_parameters_ignore_validation_and_holdout_targets(self):
        from rootgraph.optimization.association import fit as fit_nonlinear

        rng = np.random.default_rng(21)
        x = rng.normal(size=(120, len(FEATURES)))
        y = (x[:, 0] > 0).astype(int)
        split = np.r_[np.zeros(80, int), np.ones(20, int), np.full(20, 2)]
        a, _ = fit_nonlinear(x, y, split)
        changed = y.copy()
        changed[split != 0] = 1 - changed[split != 0]
        b, _ = fit_nonlinear(x, changed, split)
        self.assertEqual(a, b)
        self.assertEqual(len(a["trees"]), 100)
        self.assertTrue(np.isfinite(predict(x, a)).all())


if __name__ == "__main__":
    unittest.main()
