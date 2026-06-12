"""
End-to-end tests for the M2 batched-integration baseline.

    python tests/test_baseline.py

Verifies, with zero third-party dependencies:

1. Sample matrix has the right shape and entries, and costs exactly N*Q evals.
2. naive_sequential and batched_matvec produce identical integrals and identical
   (audited) evaluation counts.
3. PolynomialFamily integrals match the closed form to machine precision
   (the rule is exact for degree <= 2n-1), validating the whole pipeline.
4. ExponentialFamily integrals converge to sqrt(pi) exp(a^2/4) as n grows,
   exercising a genuinely non-polynomial, correlated integrand.
"""

from __future__ import annotations

import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from hermite import gauss_hermite  # noqa: E402
from families import PolynomialFamily, ExponentialFamily  # noqa: E402
from sample_matrix import build_sample_matrix  # noqa: E402
from baseline import naive_sequential, batched_matvec  # noqa: E402


_failures: list[str] = []


def check(condition: bool, message: str) -> None:
    print(f"  [{'PASS' if condition else 'FAIL'}] {message}")
    if not condition:
        _failures.append(message)


def close(a: float, b: float, *, atol: float = 1e-12, rtol: float = 1e-12) -> bool:
    return abs(a - b) <= atol + rtol * abs(b)


def test_sample_matrix() -> None:
    print("sample matrix shape / entries / evaluation count:")
    nodes, _ = gauss_hermite(6)
    fam = PolynomialFamily([[1.0, 2.0, 3.0], [0.0, -1.0, 0.0, 4.0]])  # N=2
    f_matrix, n_eval = build_sample_matrix(fam, nodes)
    q, n = len(nodes), fam.n_functions
    check(len(f_matrix) == q and all(len(r) == n for r in f_matrix), f"shape is Q x N = {q} x {n}")
    check(n_eval == q * n, f"evaluation count == Q*N == {q * n}")
    entries_ok = all(
        close(f_matrix[j][i], fam.evaluate(i, nodes[j]), atol=0.0, rtol=0.0)
        for j in range(q) for i in range(n)
    )
    check(entries_ok, "F[j][i] == f_i(x_j) exactly")


def test_methods_agree() -> None:
    print("naive_sequential and batched_matvec agree (values + eval count):")
    nodes, weights = gauss_hermite(10)
    fam = ExponentialFamily([0.3, -0.7, 1.1, 0.0, 0.5])
    i_naive, s_naive = naive_sequential(fam, nodes, weights)
    i_batch, s_batch = batched_matvec(fam, nodes, weights)
    same_vals = all(close(a, b, atol=1e-14, rtol=1e-14) for a, b in zip(i_naive, i_batch))
    check(same_vals, "integral vectors identical")
    check(s_naive.n_eval == s_batch.n_eval == fam.n_functions * len(nodes),
          f"both audited to N*Q = {fam.n_functions * len(nodes)} evals")


def test_polynomial_exact() -> None:
    print("polynomial family: baseline == closed form (exact for deg <= 2n-1):")
    n = 8  # exact through degree 15
    nodes, weights = gauss_hermite(n)
    # A few functions with mixed-sign coefficients up to degree 10.
    fam = PolynomialFamily([
        [1.0, 0.0, 2.0],                       # 1 + 2x^2
        [0.0, 3.0, 0.0, -1.0],                 # 3x - x^3
        [5.0, -2.0, 1.0, 0.0, 0.5],            # 5 - 2x + x^2 + 0.5 x^4
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],   # x^6
        [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],  # sum x^k, k=0..10
    ])
    integrals, _ = naive_sequential(fam, nodes, weights)
    worst = 0.0
    for i in range(fam.n_functions):
        exact = fam.exact_integral(i)
        worst = max(worst, abs(integrals[i] - exact) / (1.0 + abs(exact)))
    check(worst < 1e-11, f"max relative error vs closed form {worst:.2e}")


def test_exponential_convergence() -> None:
    print("exponential family: baseline -> sqrt(pi) exp(a^2/4) as n grows:")
    for a in (0.5, 1.0, 2.0):
        fam = ExponentialFamily([a])
        exact = fam.exact_integral(0)
        prev = None
        for n in (4, 8, 16, 24):
            nodes, weights = gauss_hermite(n)
            integrals, _ = naive_sequential(fam, nodes, weights)
            err = abs(integrals[0] - exact) / abs(exact)
            if prev is not None:
                # error must not grow as we refine
                if err > prev * 1.0001 and err > 1e-14:
                    check(False, f"a={a}: error increased from {prev:.2e} to {err:.2e} at n={n}")
            prev = err
        check(err < 1e-9, f"a={a}: relative error at n=24 is {err:.2e}")


def main() -> int:
    test_sample_matrix()
    test_methods_agree()
    test_polynomial_exact()
    test_exponential_convergence()
    print()
    if _failures:
        print(f"FAILED: {len(_failures)} check(s) did not pass.")
        return 1
    print("OK: all M2 baseline checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
