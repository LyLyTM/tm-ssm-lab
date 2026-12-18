"""Benchmarks for TM-SSM-style kernel-bank orthogonalization.

Run: python3 benchmarks/bench_tm_ssm.py
All targets are synthetic; this checks geometry/optimization mechanisms, not
the paper's image/speech/text/time-series benchmarks.
"""
import cmath
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tm_ssm_lab.core import (  # noqa: E402
    clustered_poles, coefficient_norm, effective_rank, fit_ridge, gd_errors,
    gram_diagnostics, hermitian_eigenvalues, nrmse, predict, random_poles,
    raw_basis, raw_gram_closed_form, ring_poles, target_kernel, tm_basis,
)


def table(title, header, rows):
    print(f"\n## {title}\n")
    print("| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))
    for row in rows:
        print("| " + " | ".join(str(x) for x in row) + " |")


def f(x, digits=4):
    return f"{x:.{digits}f}"


# 1. Ring-bank collapse: effective rank saturates at fixed radius.
rows = []
for radius in (0.5, 0.8, 0.9, 0.95, 0.99):
    row = [radius]
    for n in (8, 16, 32, 64):
        vals = hermitian_eigenvalues(raw_gram_closed_form(ring_poles(n, radius)))
        rank = effective_rank(vals)
        row.append(f"{rank:.2f} ({rank / n:.1%})")
    rows.append(row)
table("1. Ring poles: entropy effective rank (fraction)", ["radius", "N=8", "N=16", "N=32", "N=64"], rows)

# 2. Invert the headline: which ring radius gives effective rank about 5 at N=64?
rows = []
for radius in (0.70, 0.75, 0.77, 0.78, 0.80, 0.85, 0.90):
    vals = hermitian_eigenvalues(raw_gram_closed_form(ring_poles(64, radius)))
    rank = effective_rank(vals)
    cond = vals[0] / vals[-1] if vals[-1] > 0 else math.inf
    rows.append([radius, f(rank, 3), f"{rank / 64:.1%}", f"{cond:.3g}"])
table("2. N=64 ring radius needed for effective rank near 5", ["radius", "eff. rank", "fraction", "condition"], rows)

# 3. Finite horizon: TM orthonormality is an infinite-horizon statement.
poles = random_poles(12, seed=1)
rows = []
for horizon in (8, 16, 32, 64, 256, 2000):
    raw = gram_diagnostics(raw_basis(poles, horizon))
    tm = gram_diagnostics(tm_basis(poles, horizon))
    rows.append([horizon, f(raw["effective_rank"], 3), f(tm["effective_rank"], 3),
                 f"{tm['max_offdiag']:.3g}", f(tm["min_diag"], 4)])
table("3. Finite horizon, 12 random poles", ["T", "raw eff. rank", "TM eff. rank", "TM max offdiag", "TM min diag"], rows)

# 4. Identification under a gradient budget; exact optimum is shared.
rows = []
target = target_kernel(0.85 * cmath.exp(0.37j), 1024)
for n, radius in ((16, 0.9), (32, 0.9), (64, 0.9), (32, 0.8), (32, 0.99)):
    poles = ring_poles(n, radius)
    raw_cols, tm_cols = raw_basis(poles, 1024), tm_basis(poles, 1024)
    raw = gd_errors(raw_cols, target, [1, 10, 100, 1000])
    tm = gd_errors(tm_cols, target, [1])
    rows.append([n, radius, f(raw[1]), f(raw[10]), f(raw[100]), f(raw[1000]), f(tm[1])])
table("4. Readout GD NRMSE (step 1/lambda_max); TM column = shared exact optimum",
      ["N", "radius", "raw@1", "raw@10", "raw@100", "raw@1000", "TM@1"], rows)

# 5. Ridge: the same lambda is a different prior in each coordinate system.
poles = ring_poles(32, 0.9)
y = target_kernel(0.85 * cmath.exp(0.37j), 512)
rows = []
for lam in (0.0, 1e-4, 1e-3, 1e-2, 0.1, 1.0):
    cells = [lam]
    for cols in (raw_basis(poles, 512), tm_basis(poles, 512)):
        x = fit_ridge(cols, y, lam)
        cells += [f(nrmse(predict(cols, x), y), 5), f(coefficient_norm(x), 4)]
    rows.append(cells)
table("5. Ridge on clean target: error / coefficient norm", ["lambda", "raw err", "raw |x|", "TM err", "TM |x|"], rows)

# 6. Noisy identification: clean-target error after fitting noisy observations.
rows = []
raw_cols, tm_cols = raw_basis(poles, 512), tm_basis(poles, 512)
for sigma in (0.001, 0.003, 0.01, 0.03):
    totals = {}
    for seed in range(8):
        rng = random.Random(1000 + seed)
        noisy = [v + complex(rng.gauss(0, sigma), rng.gauss(0, sigma)) for v in y]
        for name, cols in (("raw", raw_cols), ("tm", tm_cols)):
            for lam in (0.0, 1e-3, 1e-2, 0.1):
                err = nrmse(predict(cols, fit_ridge(cols, noisy, lam)), y)
                totals[(name, lam)] = totals.get((name, lam), 0.0) + err / 8
    rows.append([sigma] + [f(totals[(name, lam)], 4)
                            for name in ("raw", "tm") for lam in (0.0, 1e-3, 1e-2, 0.1)])
table("6. Noisy fit, clean NRMSE (8 seeds): raw lambda sweep then TM lambda sweep",
      ["sigma", "raw 0", "raw 1e-3", "raw 1e-2", "raw .1", "TM 0", "TM 1e-3", "TM 1e-2", "TM .1"], rows)

# 7. Angular clustering collapses the bank even at radius 0.9.
rows = []
for spread in (0.1, 0.5, 1.0, 2.0, 4.0, 2 * math.pi):
    ranks = []
    for seed in range(4):
        p = clustered_poles(24, 0.9, spread, seed=seed)
        ranks.append(effective_rank(hermitian_eigenvalues(raw_gram_closed_form(p))))
    rows.append([f(spread, 3), f(sum(ranks) / len(ranks), 3), f"{sum(ranks) / len(ranks) / 24:.1%}"])
table("7. Angular spread at radius 0.9, N=24 (4 seeds)", ["spread rad", "mean eff. rank", "fraction"], rows)

# 8. Repeated poles: raw duplicates vs TM generalized continuation.
rows = []
for multiplicity in (2, 4, 8, 16):
    p = [0.8 * cmath.exp(0.3j)] * multiplicity
    raw = gram_diagnostics(raw_basis(p, 1000))
    tm = gram_diagnostics(tm_basis(p, 1000))
    rows.append([multiplicity, f(raw["effective_rank"], 3), f(tm["effective_rank"], 3),
                 f"{tm['max_offdiag']:.3g}"])
table("8. One pole repeated m times", ["m", "raw eff. rank", "TM eff. rank", "TM max offdiag"], rows)

# 9. Ordering changes TM prefixes, not the full span.
poles = random_poles(14, seed=8)
y = target_kernel(0.7 * cmath.exp(-0.4j), 1000)
rng = random.Random(7)
orders = {
    "radius desc": sorted(poles, key=abs, reverse=True),
    "radius asc": sorted(poles, key=abs),
    "shuffled": rng.sample(poles, len(poles)),
}
rows = []
for name, order in orders.items():
    cols = tm_basis(order, 1000)
    cells = [name]
    for m in (3, 5, 8, 14):
        cells.append(f(nrmse(predict(cols[:m], fit_ridge(cols[:m], y)), y), 5))
    rows.append(cells)
table("9. TM prefix approximation by pole ordering (NRMSE)", ["order", "m=3", "m=5", "m=8", "m=14"], rows)

# 10. TM cannot repair a span mismatch: target-pole radius vs bank radius.
rows = []
poles = ring_poles(32, 0.9)
for target_radius in (0.5, 0.7, 0.85, 0.9, 0.95, 0.99):
    y = target_kernel(target_radius * cmath.exp(0.37j), 2048)
    raw_cols, tm_cols = raw_basis(poles, 2048), tm_basis(poles, 2048)
    exact = nrmse(predict(tm_cols, fit_ridge(tm_cols, y)), y)
    raw10 = gd_errors(raw_cols, y, [10])[10]
    rows.append([target_radius, f(exact, 5), f(raw10, 5)])
table("10. Bank radius 0.9, target radius varies: span floor vs raw GD@10",
      ["target radius", "exact/TM@1", "raw@10"], rows)
