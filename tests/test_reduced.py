"""
Tests for the reduced-basis / EIM integration path (M4).

    python tests/test_reduced.py

Zero third-party dependencies.

Checks:
1. EIM structure: magic node indices are distinct; the interpolation matrix B is
   unit lower-triangular (diagonal 1, above-diagonal ~0).
2. Exactness: for a family spanning polynomials of degree <= d, EIM with rank =
   numerical rank reproduces the analytic integrals to machine precision.
3. Low-rank accuracy: train on a small subset of a clustered exponential family,
   integrate ALL members via EIM, and match the analytic integrals well.
4. Evaluation contract: the EIM online cost is exactly rank * N evaluations,
   far below the naive N * Q -- the measured Q/r speedup.
5. SVD-projection path obeys the Theorem 2 bound ||I - I_hat||_2 <= sigma_{r+1} ||w||_2,
   and is exact at full rank.
"""

from __future__ import annotations

import math
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from hermite import gauss_hermite  # noqa: E402
from families import PolynomialFamily, ExponentialFamily  # noqa: E402
from sample_matrix import build_sample_matrix  # noqa: E402
from baseline import naive_sequential  # noqa: E402
from reduced import (  # noqa: E402
    ReducedModel, build_reduced_model, integrate_family_eim, svd_reduced_integrals,
)

_failures: list[str] = []


def check(condition: bool, message: str) -> None:
    print(f"  [{'PASS' if condition else 'FAIL'}] {message}")
    if not condition:
        _failures.append(message)


def test_eim_structure() -> None:
    print("EIM structure (distinct magic points, unit lower-triangular B):")
    nodes, weights = gauss_hermite(24)
    rng = random.Random(3)
    fam = ExponentialFamily([1.0 + 0.25 * (rng.random() - 0.5) for _ in range(120)])
    model, _ = build_reduced_model(fam, nodes, weights, list(range(0, 120, 4)), tol=1e-10)
    r = model.rank
    check(len(set(model.magic_indices)) == r, f"{r} magic points are all distinct")
    diag_ok = all(abs(model.b_matrix[l][l] - 1.0) < 1e-14 for l in range(r))
    upper_ok = all(abs(model.b_matrix[l][k]) < 1e-12 for l in range(r) for k in range(l + 1, r))
    check(diag_ok, "B has unit diagonal")
    check(upper_ok, "B is lower-triangular (above-diagonal entries ~0)")


def test_polynomial_exactness() -> None:
    print("EIM exactness on a polynomial family (deg <= d -> exact):")
    n = 10  # quadrature exact through degree 19
    nodes, weights = gauss_hermite(n)
    # Eight functions, each a degree-<=4 polynomial; the family spans {1,x,x^2,x^3,x^4}.
    rng = random.Random(5)
    coeffs = [[rng.uniform(-1, 1) for _ in range(5)] for _ in range(8)]
    fam = PolynomialFamily(coeffs)
    # Train on all 8 (rank should resolve to 5 = number of spanning monomials).
    model, _ = build_reduced_model(fam, nodes, weights, list(range(8)), tol=1e-12)
    eim_vals, n_eval = integrate_family_eim(fam, model)
    worst = max(abs(eim_vals[i] - fam.exact_integral(i)) / (1.0 + abs(fam.exact_integral(i)))
                for i in range(8))
    check(model.rank == 5, f"numerical rank resolved to 5 (got {model.rank})")
    check(worst < 1e-11, f"EIM integrals match closed form (max rel err {worst:.2e})")
    check(n_eval == model.rank * 8, f"online cost = rank*N = {model.rank * 8} evals")


def test_low_rank_accuracy_and_speedup() -> None:
    print("EIM on clustered exponentials: accuracy + evaluation speedup:")
    nodes, weights = gauss_hermite(32)
    rng = random.Random(11)
    n_funcs = 1000
    fam = ExponentialFamily([1.0 + 0.25 * (rng.random() - 0.5) for _ in range(n_funcs)])
    train = list(range(0, n_funcs, 25))  # 40 training functions

    model, setup_eval = build_reduced_model(fam, nodes, weights, train, tol=1e-10)
    eim_vals, online_eval = integrate_family_eim(fam, model)
    naive_vals, naive_stats = naive_sequential(fam, nodes, weights)

    err_analytic = max(abs(eim_vals[i] - fam.exact_integral(i)) / abs(fam.exact_integral(i))
                       for i in range(n_funcs))
    err_naive = max(abs(eim_vals[i] - naive_vals[i]) / abs(naive_vals[i])
                    for i in range(n_funcs))
    speedup_online = naive_stats.n_eval / online_eval
    speedup_total = naive_stats.n_eval / (setup_eval + online_eval)

    print(f"    rank r = {model.rank}, Q/r = {len(nodes) / model.rank:.2f}")
    print(f"    naive evals {naive_stats.n_eval}, setup {setup_eval}, online {online_eval}")
    check(err_analytic < 1e-6, f"EIM vs analytic max rel err {err_analytic:.2e}")
    check(err_naive < 1e-6, f"EIM vs naive max rel err {err_naive:.2e}")
    check(online_eval == model.rank * n_funcs, f"online cost = rank*N = {model.rank * n_funcs}")
    check(speedup_online > 3.0, f"online evaluation speedup {speedup_online:.2f}x (~ Q/r)")
    check(speedup_total > 2.0, f"total evaluation speedup incl. setup {speedup_total:.2f}x")


def test_svd_projection_theorem2() -> None:
    print("SVD-projection path obeys Theorem 2 bound ||I - I_hat|| <= sigma_{r+1} ||w||:")
    nodes, weights = gauss_hermite(20)
    rng = random.Random(13)
    fam = ExponentialFamily([1.0 + 0.4 * (rng.random() - 0.5) for _ in range(300)])
    f_matrix, _ = build_sample_matrix(fam, nodes)
    exact, _ = naive_sequential(fam, nodes, weights)  # I = F^T w (full)
    w_norm = math.sqrt(sum(wj * wj for wj in weights))

    all_ok = True
    for r in (2, 4, 6, 8, 10):
        approx, sigma = svd_reduced_integrals(f_matrix, weights, r)
        diff = math.sqrt(sum((a - b) ** 2 for a, b in zip(approx, exact)))
        bound = sigma[r] * w_norm if r < len(sigma) else 0.0
        ok = diff <= bound * (1.0 + 1e-9) + 1e-12
        all_ok = all_ok and ok
        print(f"    r={r:>2}: ||I-I_hat||={diff:.3e}  sigma_(r+1)||w||={bound:.3e}  ok={ok}")
    check(all_ok, "error stays within sigma_{r+1} ||w||_2 at every rank")

    # Full rank reproduces the exact integral vector.
    full, _ = svd_reduced_integrals(f_matrix, weights, len(weights))
    err_full = max(abs(a - b) for a, b in zip(full, exact))
    check(err_full < 1e-11, f"full-rank SVD-projection reproduces I exactly (max err {err_full:.2e})")


def main() -> int:
    test_eim_structure()
    test_polynomial_exactness()
    test_low_rank_accuracy_and_speedup()
    test_svd_projection_theorem2()
    print()
    if _failures:
        print(f"FAILED: {len(_failures)} check(s) did not pass.")
        return 1
    print("OK: all M4 reduced-basis checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
