"""
Tests for the from-scratch Sobol sequence and QMC integration (M6).

    python tests/test_qmc.py

Checks:
1. 1D equidistribution: the first 2^m points hit each 1/2^m bin exactly once
   (per dimension) -- the van der Corput property, validating the triangular
   direction-number structure.
2. (0, m, 2)-net property on dimensions 1-2: every dyadic box of area 2^-m
   contains exactly one of the first 2^m points -- this is sensitive to the
   direction numbers, so it validates the Joe-Kuo table, not just the structure.
3. QMC convergence beats Monte Carlo: on a smooth integrand the Sobol error
   decays ~O(1/N), far faster than pseudo-random O(1/sqrt N). A wrong direction
   table would degrade QMC to MC-like, so this is the end-to-end validator.
4. Gaussian mapping: E[exp(sum a_k Y_k)] = exp(0.5 sum a_k^2) via the inverse
   normal CDF is recovered accurately.
"""

from __future__ import annotations

import math
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from qmc import sobol_sequence, qmc_mean, qmc_gaussian_mean  # noqa: E402

_failures: list[str] = []


def check(condition: bool, message: str) -> None:
    print(f"  [{'PASS' if condition else 'FAIL'}] {message}")
    if not condition:
        _failures.append(message)


def test_1d_equidistribution() -> None:
    print("1D equidistribution of the first 2^m points:")
    m = 10
    n = 1 << m
    d = 6
    pts = sobol_sequence(d, n)
    ok = True
    for j in range(d):
        bins = [0] * n
        for p in pts:
            bins[min(n - 1, int(p[j] * n))] += 1
        if any(b != 1 for b in bins):
            ok = False
            break
    check(ok, f"every dimension's {n} points hit each 1/{n} bin exactly once")


def test_2d_net_property() -> None:
    print("(0, m, 2)-net property on dimensions 1-2:")
    m = 10
    n = 1 << m
    pts = sobol_sequence(2, n)
    all_ok = True
    for a in range(0, m + 1):
        b = m - a
        cells = {}
        for p in pts:
            cx = min((1 << a) - 1, int(p[0] * (1 << a)))
            cy = min((1 << b) - 1, int(p[1] * (1 << b)))
            cells[(cx, cy)] = cells.get((cx, cy), 0) + 1
        if len(cells) != n or any(v != 1 for v in cells.values()):
            all_ok = False
            break
    check(all_ok, f"every 2^a x 2^b dyadic box (a+b={m}) holds exactly one point")


def test_qmc_beats_mc() -> None:
    print("QMC convergence vs Monte Carlo on exp(sum x) over [0,1]^d:")
    d = 5
    exact = (math.e - 1.0) ** d

    def f(p):
        return math.exp(math.fsum(p))

    print("    |   N   |  QMC rel err | MC rel err | QMC advantage |")
    qmc_errs = []
    for m in (8, 10, 12, 14):
        n = 1 << m
        qmc = qmc_mean(f, d, n, scramble_seed=None)
        qmc_err = abs(qmc - exact) / exact

        rng = random.Random(1234 + m)
        mc = math.fsum(f([rng.random() for _ in range(d)]) for _ in range(n)) / n
        mc_err = abs(mc - exact) / exact

        qmc_errs.append(qmc_err)
        print(f"    | {n:5d} | {qmc_err:.2e} | {mc_err:.2e} | {mc_err / max(qmc_err, 1e-18):.0f}x |")

    # QMC error decreases as N grows, and at N=16384 it is well below the ~1/sqrt(N)
    # Monte-Carlo level (about 1/128 for N=16384).
    check(qmc_errs[-1] < qmc_errs[0], "QMC error decreases with N")
    check(qmc_errs[-1] < 1e-3, f"QMC relative error at N=16384 is {qmc_errs[-1]:.2e} (<< MC ~1e-2)")
    # convergence rate: doubling-by-4 (N x16) should cut error by far more than MC's 4x.
    check(qmc_errs[0] / qmc_errs[-1] > 20.0,
          f"QMC error fell {qmc_errs[0] / qmc_errs[-1]:.0f}x over N x64 (MC would give ~8x)")


def test_gaussian_mapping() -> None:
    print("Gaussian mapping via inverse normal CDF:")
    d = 4
    a = [0.5, -0.3, 0.2, 0.4]

    def f(y):
        return math.exp(math.fsum(a[k] * y[k] for k in range(d)))

    exact = math.exp(0.5 * math.fsum(ak * ak for ak in a))
    est = qmc_gaussian_mean(f, d, 1 << 14, scramble_seed=7)
    rel = abs(est - exact) / exact
    check(rel < 5e-3, f"E[exp(a.Y)] = {est:.6f} vs {exact:.6f} (rel err {rel:.2e})")


def main() -> int:
    test_1d_equidistribution()
    test_2d_net_property()
    test_qmc_beats_mc()
    test_gaussian_mapping()
    print()
    if _failures:
        print(f"FAILED: {len(_failures)} check(s) did not pass.")
        return 1
    print("OK: all M6 Sobol/QMC checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
