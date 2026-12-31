"""Tests for the threshold-assurance package."""
import os, sys, unittest
import numpy as np
from scipy import stats
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from assurance.copula import CopulaPopulation
from assurance.data import DATASETS, get
from assurance.pipeline import calibration_scores, factories, holdout
from assurance.rules import (shift_distance, allowed_misses, assurance_probability, attainment_distribution, min_positives,
                             missed_distribution, select_threshold)


class TestRules(unittest.TestCase):
    def test_known_minimum_sample_sizes(self):
        self.assertEqual([min_positives(s) for s in (.90, .95, .98, .99)], [29, 59, 149, 299])

    def test_assured_rule_is_the_largest_valid_k(self):
        for n in (59, 93, 159, 300, 1000):
            k = allowed_misses(n, .95, "assured")
            self.assertGreaterEqual(assurance_probability(n, k, .95), .95)
            self.assertLess(assurance_probability(n, k + 1, .95), .95)

    def test_infeasible_rule_flags_everyone(self):
        self.assertIsNone(allowed_misses(58, .95, "assured"))
        self.assertEqual(select_threshold(np.arange(58.), .95, "assured"), -np.inf)
        self.assertIsNone(allowed_misses(18, .95, "conformal"))
        self.assertEqual(allowed_misses(19, .95, "conformal"), 0)

    def test_floating_point_boundary(self):
        self.assertEqual(allowed_misses(160, .95, "empirical"), 8)
        self.assertEqual(allowed_misses(159, .95, "conformal"), 7)

    def test_empirical_and_conformal_differ_by_at_most_one(self):
        for s in (.90, .95, .98):
            for n in range(100, 3000):
                d = allowed_misses(n, s, "empirical") - allowed_misses(n, s, "conformal")
                self.assertIn(d, (0, 1))

    def test_threshold_misses_exactly_k(self):
        x = np.random.default_rng(0).normal(size=200)
        for r in ("empirical", "conformal", "assured"):
            self.assertEqual((x < select_threshold(x, .95, r)).sum(), allowed_misses(200, .95, r))

    def test_beta_law_by_monte_carlo(self):
        rng = np.random.default_rng(1); n, k = 80, 4
        true = 1 - np.sort(rng.uniform(size=(20000, n)), axis=1)[:, k]
        self.assertGreater(stats.kstest(true, attainment_distribution(n, k).cdf).pvalue, .001)
        self.assertAlmostEqual((true >= .95).mean(), assurance_probability(n, k, .95), delta=.015)
        self.assertAlmostEqual(missed_distribution(n, k, 50).mean(), 50 * (k + 1) / (n + 1), places=9)

    def test_bad_input(self):
        with self.assertRaises(ValueError): allowed_misses(0, .95)
        with self.assertRaises(ValueError): allowed_misses(50, 1.0)
        with self.assertRaises(ValueError): allowed_misses(50, .95, "other")
        with self.assertRaises(ValueError): select_threshold([1., np.nan])


class TestDataAndPipeline(unittest.TestCase):
    def test_datasets(self):
        got = {n: (get(n).X.shape, int(get(n).y.sum())) for n in DATASETS}
        self.assertEqual(got, {"wdbc": ((569, 30), 212), "original": ((699, 9), 241), "mammographic": ((830, 4), 403)})
        self.assertNotIn("birads", get("mammographic").feature_names)

    def test_holdouts_are_disjoint_and_grouped(self):
        for n in DATASETS:
            d = get(n)
            for f in (.25, .4, .5):
                a, b = holdout(d.y, d.groups, f, 3)
                self.assertEqual(len(np.intersect1d(a, b)), 0); self.assertEqual(len(a) + len(b), len(d.y))
                self.assertAlmostEqual(len(b) / len(d.y), f, delta=.03)
                if d.groups is not None:
                    self.assertFalse(set(d.groups[a]) & set(d.groups[b]))

    def test_calibration_sizes(self):
        d = get("wdbc"); a, b = holdout(d.y, None, .25, 0)
        c = calibration_scores(factories()["LR"], d.X[a], d.y[a], None, d.X[b], 0)
        n = d.y[a].sum()
        self.assertEqual(len(c["cross-fitted"][0]), n); self.assertEqual(len(c["resubstitution"][0]), n)
        self.assertAlmostEqual(len(c["split"][0]), .4 * n, delta=1)

    def test_keras_dnn_wrapper(self):
        try:
            import tensorflow  # noqa: F401
        except ImportError:
            self.skipTest("TensorFlow is not installed")
        from assurance.dnn import dnn_factory
        from assurance.pipeline import fit, score
        d = get("wdbc"); p = score(fit(dnn_factory, d.X, d.y), d.X)
        self.assertEqual(p.shape, d.y.shape); self.assertGreater(((p >= .5) == d.y).mean(), .9)

    def test_copula_marginals(self):
        d = get("wdbc"); p = CopulaPopulation(d.X, d.y); z = p.draw(20000, 1, np.random.default_rng(0))
        np.testing.assert_allclose(z.mean(0), d.X[d.y == 1].mean(0), rtol=.03)

    def test_margin_rule(self):
        self.assertEqual([min_positives(.95, margin=m) for m in (0, .01, .02, .03, .04)], [59, 74, 99, 149, 299])
        self.assertIsNone(min_positives(.95, margin=.05)); self.assertIsNone(allowed_misses(500, .95, margin=.05))
        self.assertEqual(select_threshold(np.arange(500), .95, margin=.06), float("-inf"))

    def test_shift_bounds_loss_of_sensitivity(self):
        r = np.random.default_rng(2); a, b = r.normal(0, 1, 4000), r.normal(-.3, 1.2, 4000); D = shift_distance(a, b)
        t = np.linspace(-4, 4, 400); loss = np.array([(a >= u).mean() - (b >= u).mean() for u in t])
        self.assertLessEqual(loss.max(), D + 1e-12); self.assertEqual(shift_distance(a, a), 0.0)

    def test_audit_sheet(self):
        import pandas as pd
        f = pd.read_csv("data/study8_audit.csv"); self.assertEqual(len(f), 59); self.assertFalse(f.pmid.duplicated().any())
        g = f[f.detected.notna()]; self.assertTrue((g.detected <= g.n_cancers).all())


if __name__ == "__main__":
    unittest.main()
