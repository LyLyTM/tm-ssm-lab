"""Takenaka-Malmquist orthogonalization of diagonal-SSM kernel banks.

Pure-Python simulation inspired by TM-SSM (arXiv:2612.21828).  A normalized
diagonal-SSM mode with pole ``a`` is represented by the coefficient sequence

    k_a[t] = sqrt(1-|a|^2) * conj(a)^t,      t = 0, 1, ...

which is the Taylor series of a Szego kernel.  The Takenaka-Malmquist (TM)
system built from ordered poles a_0..a_{N-1} is

    e_n(z) = sqrt(1-|a_n|^2)/(1-conj(a_n) z)
             * prod_{k<n} (z-a_k)/(1-conj(a_k) z).

For distinct poles the TM system spans exactly the same space as the raw
kernels; it changes coordinates/geometry, not expressivity.  At repeated
poles it gives the generalized-kernel continuation, whereas raw columns are
literally duplicated.
"""
from __future__ import annotations

import cmath
import math
import random
from typing import Iterable, Sequence

Pole = complex
Column = list[complex]
Matrix = list[list[complex]]


def _check_poles(poles: Sequence[Pole]) -> list[Pole]:
    out = [complex(a) for a in poles]
    if not out:
        raise ValueError("at least one pole is required")
    if any(abs(a) >= 1.0 for a in out):
        raise ValueError("poles must lie strictly inside the unit disk")
    return out


def _check_horizon(horizon: int) -> int:
    if horizon <= 0:
        raise ValueError("horizon must be positive")
    return int(horizon)


def raw_basis(poles: Sequence[Pole], horizon: int) -> list[Column]:
    """Truncated normalized damped-exponential (Szego) kernel columns."""
    poles = _check_poles(poles)
    horizon = _check_horizon(horizon)
    cols: list[Column] = []
    for a in poles:
        scale = math.sqrt(1.0 - abs(a) ** 2)
        step = a.conjugate()
        value = scale + 0j
        col = []
        for _ in range(horizon):
            col.append(value)
            value *= step
        cols.append(col)
    return cols


def tm_basis(poles: Sequence[Pole], horizon: int) -> list[Column]:
    """Truncated Takenaka-Malmquist columns for ordered poles.

    The Blaschke product is updated incrementally.  Multiplying a series f
    by (z-a)/(1-conj(a)z) uses
        g_t = f_{t-1} - a f_t + conj(a) g_{t-1},
    so constructing every column costs O(N*T), not O(N^2*T).
    """
    poles = _check_poles(poles)
    horizon = _check_horizon(horizon)
    blaschke = [0j] * horizon
    blaschke[0] = 1.0 + 0j
    cols: list[Column] = []
    for a in poles:
        scale = math.sqrt(1.0 - abs(a) ** 2)
        col = [0j] * horizon
        prev = 0j
        for t in range(horizon):
            prev = blaschke[t] + a.conjugate() * prev
            col[t] = scale * prev
        cols.append(col)
        nxt = [0j] * horizon
        for t in range(horizon):
            rhs = (blaschke[t - 1] if t else 0j) - a * blaschke[t]
            nxt[t] = rhs + (a.conjugate() * nxt[t - 1] if t else 0j)
        blaschke = nxt
    return cols


def gram(cols: Sequence[Column]) -> Matrix:
    if not cols:
        raise ValueError("at least one column is required")
    horizon = len(cols[0])
    if any(len(c) != horizon for c in cols):
        raise ValueError("columns must share a horizon")
    return [[sum(x.conjugate() * y for x, y in zip(ci, cj)) for cj in cols]
            for ci in cols]


def raw_gram_closed_form(poles: Sequence[Pole]) -> Matrix:
    """Infinite-horizon Gram of normalized raw kernels."""
    poles = _check_poles(poles)
    return [[math.sqrt(1 - abs(a) ** 2) * math.sqrt(1 - abs(b) ** 2)
             / (1 - a * b.conjugate()) for b in poles] for a in poles]


def hermitian_eigenvalues(matrix: Matrix, tol: float = 1e-12,
                           max_sweeps: int = 100) -> list[float]:
    """Eigenvalues of a Hermitian matrix by cyclic Jacobi rotations."""
    n = len(matrix)
    if n == 0 or any(len(row) != n for row in matrix):
        raise ValueError("matrix must be non-empty and square")
    a = [row[:] for row in matrix]
    for _ in range(max_sweeps):
        off = math.sqrt(sum(abs(a[i][j]) ** 2 for i in range(n)
                            for j in range(n) if i != j))
        if off <= tol:
            break
        for p in range(n - 1):
            for q in range(p + 1, n):
                apq = a[p][q]
                if abs(apq) <= 1e-15:
                    continue
                # Similarity by a diagonal phase makes a[p][q] real.
                phase = cmath.exp(-1j * cmath.phase(apq))
                for k in range(n):
                    a[k][q] *= phase
                    a[q][k] *= phase.conjugate()
                app, aqq, apq_real = a[p][p].real, a[q][q].real, a[p][q].real
                theta = (0.5 * math.atan2(2 * apq_real, app - aqq)
                         if abs(app - aqq) > 1e-300 else math.pi / 4)
                c, s = math.cos(theta), math.sin(theta)
                for k in range(n):
                    akp, akq = a[k][p], a[k][q]
                    a[k][p] = c * akp + s * akq
                    a[k][q] = -s * akp + c * akq
                for k in range(n):
                    apk, aqk = a[p][k], a[q][k]
                    a[p][k] = c * apk + s * aqk
                    a[q][k] = -s * apk + c * aqk
    return sorted((a[i][i].real for i in range(n)), reverse=True)


def effective_rank(eigenvalues: Iterable[float]) -> float:
    """Entropy effective rank exp(H(p)), p_i=lambda_i/sum(lambda)."""
    vals = [max(float(v), 0.0) for v in eigenvalues]
    total = sum(vals)
    if total <= 0:
        raise ValueError("eigenvalues must have positive trace")
    return math.exp(-sum((v / total) * math.log(v / total)
                         for v in vals if v > 0))


def gram_diagnostics(cols: Sequence[Column]) -> dict[str, float]:
    g = gram(cols)
    vals = hermitian_eigenvalues(g)
    n = len(cols)
    return {
        "effective_rank": effective_rank(vals),
        "effective_fraction": effective_rank(vals) / n,
        "lambda_max": vals[0],
        "lambda_min": vals[-1],
        "condition": vals[0] / vals[-1] if vals[-1] > 0 else math.inf,
        "max_offdiag": max((abs(g[i][j]) for i in range(n) for j in range(n)
                            if i != j), default=0.0),
        "min_diag": min(g[i][i].real for i in range(n)),
        "max_diag": max(g[i][i].real for i in range(n)),
    }


def solve_linear(matrix: Matrix, rhs: Sequence[complex]) -> list[complex]:
    """Complex Gaussian elimination with partial pivoting."""
    n = len(matrix)
    if n == 0 or len(rhs) != n or any(len(row) != n for row in matrix):
        raise ValueError("matrix/rhs shapes do not match")
    aug = [row[:] + [complex(rhs[i])] for i, row in enumerate(matrix)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot][col]) <= 1e-14:
            raise ValueError("singular system")
        aug[col], aug[pivot] = aug[pivot], aug[col]
        div = aug[col][col]
        aug[col] = [v / div for v in aug[col]]
        for row in range(n):
            if row == col:
                continue
            factor = aug[row][col]
            if factor:
                aug[row] = [v - factor * w for v, w in zip(aug[row], aug[col])]
    return [aug[i][-1] for i in range(n)]


def predict(cols: Sequence[Column], coeffs: Sequence[complex]) -> Column:
    if len(cols) != len(coeffs):
        raise ValueError("coefficient count must match column count")
    horizon = len(cols[0])
    return [sum(cols[j][t] * coeffs[j] for j in range(len(cols)))
            for t in range(horizon)]


def nrmse(prediction: Sequence[complex], target: Sequence[complex]) -> float:
    if len(prediction) != len(target) or not target:
        raise ValueError("prediction/target shapes do not match")
    denom = sum(abs(v) ** 2 for v in target)
    if denom == 0:
        raise ValueError("target must be non-zero")
    return math.sqrt(sum(abs(p - y) ** 2 for p, y in zip(prediction, target))
                     / denom)


def fit_ridge(cols: Sequence[Column], target: Sequence[complex],
              lam: float = 0.0) -> list[complex]:
    """Solve (Phi^H Phi + lam I)x = Phi^H y in the supplied coordinates."""
    if lam < 0:
        raise ValueError("lambda must be non-negative")
    g = gram(cols)
    for i in range(len(g)):
        g[i][i] += lam
    rhs = [sum(c[t].conjugate() * target[t] for t in range(len(target)))
           for c in cols]
    return solve_linear(g, rhs)


def gd_errors(cols: Sequence[Column], target: Sequence[complex],
              checkpoints: Sequence[int]) -> dict[int, float]:
    """Full-batch GD on readout coefficients, step 1/lambda_max(Gram)."""
    if any(k < 0 for k in checkpoints):
        raise ValueError("checkpoints must be non-negative")
    g = gram(cols)
    rhs = [sum(c[t].conjugate() * target[t] for t in range(len(target)))
           for c in cols]
    step = 1.0 / hermitian_eigenvalues(g)[0]
    x = [0j] * len(cols)
    wanted = set(checkpoints)
    out: dict[int, float] = {}
    for iteration in range(max(wanted, default=0) + 1):
        if iteration in wanted:
            out[iteration] = nrmse(predict(cols, x), target)
        grad = [sum(g[i][j] * x[j] for j in range(len(cols))) - rhs[i]
                for i in range(len(cols))]
        x = [x[i] - step * grad[i] for i in range(len(cols))]
    return out


def ring_poles(n: int, radius: float, phase: float = 0.0) -> list[Pole]:
    if n <= 0 or not 0 <= radius < 1:
        raise ValueError("need n>0 and 0<=radius<1")
    return [radius * cmath.exp(1j * (phase + 2 * math.pi * i / n))
            for i in range(n)]


def clustered_poles(n: int, radius: float, angular_spread: float,
                    seed: int = 0) -> list[Pole]:
    """Poles with angles uniform in [-spread/2, spread/2]."""
    if n <= 0 or not 0 <= radius < 1 or angular_spread < 0:
        raise ValueError("invalid clustered-pole parameters")
    rng = random.Random(seed)
    return [radius * cmath.exp(1j * rng.uniform(-angular_spread / 2,
                                                angular_spread / 2))
            for _ in range(n)]


def random_poles(n: int, seed: int = 0, radius_lo: float = 0.2,
                 radius_hi: float = 0.95) -> list[Pole]:
    if n <= 0 or not 0 <= radius_lo <= radius_hi < 1:
        raise ValueError("invalid random-pole parameters")
    rng = random.Random(seed)
    return [rng.uniform(radius_lo, radius_hi)
            * cmath.exp(1j * rng.uniform(-math.pi, math.pi))
            for _ in range(n)]


def target_kernel(pole: Pole, horizon: int) -> Column:
    return raw_basis([pole], horizon)[0]


def coefficient_norm(coeffs: Sequence[complex]) -> float:
    return math.sqrt(sum(abs(c) ** 2 for c in coeffs))
