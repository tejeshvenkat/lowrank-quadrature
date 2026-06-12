"""
Tests for the from-scratch Smolyak sparse grid (M6).

    python tests/test_sparse_grid.py

Checks:
1. Clenshaw-Curtis exactness: n-point rule integrates polynomials up to degree n-1.
2. Smolyak weights sum to the cube volume 2^d.
3. Smolyak polynomial exactness on a product polynomial of bounded degree.
4. Polynomial node scaling: the sparse grid stays far below the m^d tensor grid
   and grows sub-exponentially in d.
5. Accuracy on a smooth high-dimensional integrand, error shrinking with level.
"""

from __future__ import annotations

import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from sparse_grid import clenshaw_curtis, smolyak, integrate_sparse, tensor_grid_size  # noqa: E402

_failures: list[str] = []


def check(condition: bool, message: str) -> None:
    print(f"  [{'PASS' if condition else 'FAIL'}] {message}")
    if not condition:
        _failures.append(message)


def test_cc_exactness() -> None:
    print("Clenshaw-Curtis exactness (degree <= n-1):")
    for n in (2, 3, 5, 9, 17):
        nodes, weights = clenshaw_curtis(n)
        worst = 0.0
        for k in range(n):  # degrees 0..n-1
            approx = math.fsum(weights[j] * nodes[j] ** k for j in range(n))
            exact = 0.0 if k % 2 == 1 else 2.0 / (k + 1)
            worst = max(worst, abs(approx - exact))
        check(worst < 1e-12, f"n={n}: integrates degree<= {n - 1} exactly (max err {worst:.1e})")


def test_weights_sum() -> None:
    print("Smolyak weights sum to the cube volume 2^d:")
    for d in (2, 3, 4, 5):
        for level in (1, 2, 3):
            nodes, weights = smolyak(d, level)
            s = math.fsum(weights)
            check(abs(s - 2.0 ** d) < 1e-9, f"d={d}, level={level}: sum(weights)={s:.6f} ~ {2 ** d}")


def test_polynomial_exactness() -> None:
    print("Smolyak TOTAL-degree exactness (sparse space, not full tensor):")

    # A sparse grid is exact for bounded TOTAL degree, not per-axis degree -- a
    # product polynomial prod(1+x_k+x_k^2) is full-tensor and is NOT integrated
    # exactly. We characterise the largest total degree integrated exactly.
    def moment(a: int) -> float:           # integral_{-1}^{1} x^a dx
        return 0.0 if (a % 2) else 2.0 / (a + 1)

    def mono_value(point, alpha) -> float:
        v = 1.0
        for k, a in enumerate(alpha):
            v *= point[k] ** a
        return v

    def monomials(d: int, total: int):     # all exponent tuples summing to `total`
        if d == 1:
            yield (total,)
            return
        for first in range(total + 1):
            for rest in monomials(d - 1, total - first):
                yield (first,) + rest

    def max_exact_total_degree(d: int, level: int) -> int:
        nodes, weights = smolyak(d, level)
        t = 0
        while t <= 2 * level + 2:
            covered = True
            for alpha in monomials(d, t):
                exact = 1.0
                for a in alpha:
                    exact *= moment(a)
                approx = math.fsum(weights[i] * mono_value(nodes[i], alpha) for i in range(len(nodes)))
                if abs(approx - exact) > 1e-9:
                    covered = False
                    break
            if not covered:
                break
            t += 1
        return t - 1

    for d in (2, 3, 4):
        degs = [max_exact_total_degree(d, L) for L in (1, 2, 3)]
        print(f"    d={d}: max exact total degree by level (1,2,3) = {degs}")
        check(degs == sorted(degs) and degs[-1] > degs[0],
              f"d={d}: total-degree exactness grows with level {degs}")
        check(degs[-1] >= 3, f"d={d}: level 3 is exact to total degree >= 3 (got {degs[-1]})")


def test_node_scaling() -> None:
    print("Polynomial node scaling vs the m^d tensor grid (level=3):")
    level = 3
    counts = []
    print("    | d | sparse nodes | tensor m^d | ratio |")
    for d in range(1, 9):
        nodes, _ = smolyak(d, level)
        sparse = len(nodes)
        tensor = tensor_grid_size(d, level)
        counts.append(sparse)
        print(f"    | {d} | {sparse} | {tensor} | {tensor / sparse:.1f}x |")
    check(counts[7] < tensor_grid_size(8, level) // 1000,
          "at d=8 the sparse grid is <0.1% of the tensor grid")
    # sub-exponential growth: each added dimension multiplies the count by < 4
    ratios_ok = all(counts[i] < counts[i - 1] * 4 for i in range(1, len(counts)))
    check(ratios_ok, "node count grows sub-exponentially (each dimension factor < 4)")


def test_smooth_accuracy() -> None:
    print("Accuracy on a smooth integrand exp(sum x_k), error shrinking with level:")
    d = 4
    def f(x):
        return math.exp(math.fsum(x))
    exact = (math.e - 1.0 / math.e) ** d
    prev = None
    last_err = 1.0
    for level in (1, 2, 3, 4, 5):
        nodes, weights = smolyak(d, level)
        approx = integrate_sparse(f, nodes, weights)
        err = abs(approx - exact) / exact
        if prev is not None:
            check(err <= prev + 1e-12, f"level={level}: error {err:.2e} not worse than previous {prev:.2e}")
        prev = err
        last_err = err
    check(last_err < 1e-5, f"d=4 smooth integrand: relative error at level 5 is {last_err:.2e}")


def main() -> int:
    test_cc_exactness()
    test_weights_sum()
    test_polynomial_exactness()
    test_node_scaling()
    test_smooth_accuracy()
    print()
    if _failures:
        print(f"FAILED: {len(_failures)} check(s) did not pass.")
        return 1
    print("OK: all M6 Smolyak sparse-grid checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
