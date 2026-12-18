import cmath
import math
import unittest

from tm_ssm_lab.core import (
    clustered_poles, coefficient_norm, effective_rank, fit_ridge, gd_errors,
    gram, gram_diagnostics, hermitian_eigenvalues, nrmse, predict,
    random_poles, raw_basis, raw_gram_closed_form, ring_poles, target_kernel,
    tm_basis,
)


class TestTMSSMLab(unittest.TestCase):
    def test_raw_gram_matches_closed_form(self):
        poles = random_poles(9, seed=3)
        numeric = gram(raw_basis(poles, 3000))
        exact = raw_gram_closed_form(poles)
        for i in range(9):
            for j in range(9):
                self.assertAlmostEqual(numeric[i][j], exact[i][j], places=10)

    def test_tm_orthonormal_random_poles(self):
        poles = random_poles(12, seed=4)
        d = gram_diagnostics(tm_basis(poles, 2000))
        self.assertLess(d["max_offdiag"], 1e-10)
        self.assertAlmostEqual(d["min_diag"], 1.0, places=9)
        self.assertAlmostEqual(d["effective_rank"], 12.0, places=7)

    def test_tm_repeated_poles_stay_orthonormal(self):
        poles = [0.8 * cmath.exp(0.3j)] * 8
        raw = gram_diagnostics(raw_basis(poles, 1000))
        tm = gram_diagnostics(tm_basis(poles, 1000))
        self.assertAlmostEqual(raw["effective_rank"], 1.0, places=8)
        self.assertAlmostEqual(tm["effective_rank"], 8.0, places=7)
        self.assertLess(tm["max_offdiag"], 1e-10)

    def test_ring_effective_rank_saturates(self):
        ranks = []
        for n in (8, 16, 32, 64):
            vals = hermitian_eigenvalues(raw_gram_closed_form(ring_poles(n, 0.8)))
            ranks.append(effective_rank(vals))
        self.assertLess(ranks[-1] - ranks[-2], 0.01)
        self.assertLess(ranks[-1] / 64, ranks[0] / 8 / 5)

    def test_radius_controls_collapse(self):
        def rank(r):
            return effective_rank(hermitian_eigenvalues(
                raw_gram_closed_form(ring_poles(32, r))))
        self.assertLess(rank(0.5), rank(0.8))
        self.assertLess(rank(0.8), rank(0.95))
        self.assertGreater(rank(0.99), 31.0)

    def test_exact_fit_same_span_distinct_poles(self):
        poles = ring_poles(16, 0.9)
        y = target_kernel(0.85 * cmath.exp(0.37j), 512)
        errors = []
        for cols in (raw_basis(poles, 512), tm_basis(poles, 512)):
            errors.append(nrmse(predict(cols, fit_ridge(cols, y)), y))
        self.assertAlmostEqual(errors[0], errors[1], places=9)

    def test_tm_gd_reaches_optimum_in_one_step(self):
        poles = ring_poles(32, 0.9)
        y = target_kernel(0.85 * cmath.exp(0.37j), 512)
        raw = gd_errors(raw_basis(poles, 512), y, [1, 10, 100])
        tm = gd_errors(tm_basis(poles, 512), y, [1, 10, 100])
        exact = nrmse(predict(tm_basis(poles, 512),
                              fit_ridge(tm_basis(poles, 512), y)), y)
        self.assertAlmostEqual(tm[1], exact, places=10)
        self.assertGreater(raw[10], tm[10] * 2)

    def test_finite_horizon_tm_not_exactly_orthonormal(self):
        poles = random_poles(12, seed=1)
        short = gram_diagnostics(tm_basis(poles, 8))
        long = gram_diagnostics(tm_basis(poles, 2000))
        self.assertGreater(short["max_offdiag"], 0.05)
        self.assertLess(short["min_diag"], 0.2)
        self.assertLess(long["max_offdiag"], 1e-10)

    def test_ordering_changes_prefix_not_full_span(self):
        poles = random_poles(14, seed=8)
        y = target_kernel(0.7 * cmath.exp(-0.4j), 1000)
        orders = [sorted(poles, key=abs, reverse=True),
                  sorted(poles, key=abs)]
        prefix_errors, full_errors = [], []
        for order in orders:
            cols = tm_basis(order, 1000)
            prefix_errors.append(nrmse(
                predict(cols[:5], fit_ridge(cols[:5], y)), y))
            full_errors.append(nrmse(predict(cols, fit_ridge(cols, y)), y))
        self.assertGreater(abs(prefix_errors[0] - prefix_errors[1]), 0.01)
        self.assertAlmostEqual(full_errors[0], full_errors[1], places=9)

    def test_ridge_geometry_differs_by_coordinates(self):
        poles = ring_poles(32, 0.9)
        y = target_kernel(0.85 * cmath.exp(0.37j), 512)
        errors, norms = [], []
        for cols in (raw_basis(poles, 512), tm_basis(poles, 512)):
            coeffs = fit_ridge(cols, y, lam=0.1)
            errors.append(nrmse(predict(cols, coeffs), y))
            norms.append(coefficient_norm(coeffs))
        # Same lambda is not the same prior: raw-coordinate ridge shrinks
        # ill-conditioned directions much harder and can win on clean error.
        self.assertLess(errors[0], errors[1])
        self.assertLess(norms[0], norms[1])

    def test_clustered_poles_collapse_more(self):
        def rank(spread):
            poles = clustered_poles(24, 0.9, spread, seed=5)
            return effective_rank(hermitian_eigenvalues(
                raw_gram_closed_form(poles)))
        self.assertLess(rank(0.2), rank(2 * math.pi))

    def test_invalid_pole_rejected(self):
        with self.assertRaises(ValueError):
            raw_basis([1.0 + 0j], 10)
        with self.assertRaises(ValueError):
            tm_basis([0.5], 0)


if __name__ == "__main__":
    unittest.main()
