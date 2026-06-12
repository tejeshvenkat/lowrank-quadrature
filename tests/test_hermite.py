"""
Exactness tests for the from-scratch Gauss-Hermite rule (Theorem 0).

Run with plain CPython, no test framework required:

    python tests/test_hermite.py

Exit code 0 = all checks passed, 1 = a check failed.

What is verified
----------------
1. Known small rules (n = 1, 2, 3) match closed-form nodes/weights.
2. Weights are positive and sum to mu_0 = sqrt(pi); nodes are symmetric.
3. EXACTNESS (Theorem 0): every monomial moment up to degree 2n-1 is
   reproduced to machine precision.
4. TIGHTNESS: at degree exactly 2n the rule is NOT exact, and the residual
   equals the predicted Gauss-Hermite error  n! sqrt(pi) / 2^n  (the error
   constant from the README), confirming both the nodes/weights AND the
   error formula simultaneously.
5. The standard-normal transform reproduces Gaussian moments E[Y^k] for
   Y ~ N(0,1) up to degree 2n-1, and its weights sum to 1.
"""

from __future__ import annotations

import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from hermite import gauss_hermite, gauss_hermite_normal, integrate  # noqa: E402


# --------------------------------------------------------------------------- #
#  Closed-form reference values                                                #
# --------------------------------------------------------------------------- #
def hermite_moment(k: int) -> float:
    """Exact value of  integral x^k exp(-x^2) dx  over the whole real line.

    Odd k -> 0.  Even k = 2m -> (2m-1)!! * sqrt(pi) / 2^m.
    """
    if k % 2 == 1:
        return 0.0
    m = k // 2
    double_fact = 1.0
    for j in range(1, 2 * m, 2):  # 1 * 3 * ... * (2m-1); empty product = 1 for m=0
        double_fact *= j
    return double_fact * math.sqrt(math.pi) / (2.0 ** m)


def gaussian_moment(k: int) -> float:
    """Exact E[Y^k] for Y ~ N(0,1).  Odd k -> 0, even k = 2m -> (2m-1)!!."""
    if k % 2 == 1:
        return 0.0
    m = k // 2
    df = 1.0
    for j in range(1, 2 * m, 2):
        df *= j
    return df


def factorial(n: int) -> float:
    out = 1.0
    for j in range(2, n + 1):
        out *= j
    return out


# --------------------------------------------------------------------------- #
#  Tiny test harness (zero dependencies)                                       #
# --------------------------------------------------------------------------- #
_failures: list[str] = []


def check(condition: bool, message: str) -> None:
    status = "PASS" if condition else "FAIL"
    print(f"  [{status}] {message}")
    if not condition:
        _failures.append(message)


def close(a: float, b: float, *, atol: float = 1e-12, rtol: float = 1e-12) -> bool:
    return abs(a - b) <= atol + rtol * abs(b)


# --------------------------------------------------------------------------- #
#  1. Known small rules                                                        #
# --------------------------------------------------------------------------- #
def test_known_small_rules() -> None:
    print("known small rules (closed form):")
    sqrt_pi = math.sqrt(math.pi)

    x1, w1 = gauss_hermite(1)
    check(close(x1[0], 0.0, atol=1e-14) and close(w1[0], sqrt_pi), "n=1: node 0, weight sqrt(pi)")

    x2, w2 = gauss_hermite(2)
    check(close(x2[0], -1.0 / math.sqrt(2.0)) and close(x2[1], 1.0 / math.sqrt(2.0)),
          "n=2: nodes +-1/sqrt(2)")
    check(close(w2[0], sqrt_pi / 2.0) and close(w2[1], sqrt_pi / 2.0),
          "n=2: weights sqrt(pi)/2")

    x3, w3 = gauss_hermite(3)
    check(close(x3[0], -math.sqrt(1.5)) and close(x3[1], 0.0, atol=1e-13)
          and close(x3[2], math.sqrt(1.5)),
          "n=3: nodes 0, +-sqrt(3/2)")
    check(close(w3[0], sqrt_pi / 6.0) and close(w3[1], 2.0 * sqrt_pi / 3.0)
          and close(w3[2], sqrt_pi / 6.0),
          "n=3: weights sqrt(pi)/6, 2sqrt(pi)/3, sqrt(pi)/6")


# --------------------------------------------------------------------------- #
#  2. Structural properties                                                    #
# --------------------------------------------------------------------------- #
def test_structure() -> None:
    print("structural properties (weights > 0, sum, symmetry):")
    sqrt_pi = math.sqrt(math.pi)
    for n in range(1, 33):
        x, w = gauss_hermite(n)
        check(all(wj > 0.0 for wj in w), f"n={n}: all weights positive")
        check(close(sum(w), sqrt_pi, atol=1e-12, rtol=1e-12), f"n={n}: weights sum to sqrt(pi)")
        # node/weight symmetry about 0
        sym = max(
            max(abs(x[j] + x[n - 1 - j]) for j in range(n)),
            max(abs(w[j] - w[n - 1 - j]) for j in range(n)),
        )
        check(sym < 1e-11, f"n={n}: nodes/weights symmetric about 0 (max dev {sym:.2e})")


# --------------------------------------------------------------------------- #
#  3. Exactness up to degree 2n-1  (Theorem 0)                                 #
# --------------------------------------------------------------------------- #
def test_exactness() -> None:
    print("polynomial exactness up to degree 2n-1 (Theorem 0):")
    # In exact arithmetic the rule is exact through degree 2n-1.  In floating
    # point the realised error is bounded by the CONDITIONING of the weighted
    # sum:  eps * sum_j |w_j| |x_j|^k.  High-degree monomials at the outer nodes
    # are enormous (|x|^k ~ 1e24 for n=16, k=31) and must cancel, so the right
    # denominator for "is this exact?" is the summation scale, not the (often
    # zero) exact value.  Measuring against it is the honest metric for a dot
    # product; against `1 + |exact|` an odd moment of 0 would look broken when it
    # is in fact accurate to machine epsilon.
    for n in range(1, 17):
        x, w = gauss_hermite(n)
        worst = 0.0
        worst_k = -1
        for k in range(0, 2 * n):  # degrees 0 .. 2n-1
            approx = 0.0
            scale = 0.0
            for xj, wj in zip(x, w):
                term = wj * xj ** k
                approx += term
                scale += abs(term)
            exact = hermite_moment(k)
            denom = scale if scale > 1.0 else 1.0
            err = abs(approx - exact) / denom
            if err > worst:
                worst, worst_k = err, k
        check(worst < 1e-12, f"n={n}: max conditioned moment error {worst:.2e} at degree {worst_k}")


# --------------------------------------------------------------------------- #
#  4. Tightness: degree-2n residual equals the predicted error constant        #
# --------------------------------------------------------------------------- #
def test_tightness() -> None:
    print("tightness: degree-2n error equals n! sqrt(pi) / 2^n (README error formula):")
    for n in range(1, 13):
        x, w = gauss_hermite(n)
        approx = integrate(lambda t: t ** (2 * n), x, w)
        exact = hermite_moment(2 * n)
        residual = exact - approx                      # I - Q
        predicted = factorial(n) * math.sqrt(math.pi) / (2.0 ** n)
        rel = abs(residual - predicted) / predicted
        check(rel < 1e-8,
              f"n={n}: I-Q={residual:.6e}, predicted={predicted:.6e}, rel err {rel:.2e}")


# --------------------------------------------------------------------------- #
#  5. Standard-normal transform                                               #
# --------------------------------------------------------------------------- #
def test_normal_moments() -> None:
    print("standard-normal transform reproduces Gaussian moments:")
    for n in range(1, 13):
        y, w = gauss_hermite_normal(n)
        check(close(sum(w), 1.0, atol=1e-12, rtol=1e-12), f"n={n}: normal weights sum to 1")
        worst, worst_k = 0.0, -1
        for k in range(0, 2 * n):
            approx = 0.0
            scale = 0.0
            for yj, wj in zip(y, w):
                term = wj * yj ** k
                approx += term
                scale += abs(term)
            exact = gaussian_moment(k)
            denom = scale if scale > 1.0 else 1.0
            err = abs(approx - exact) / denom
            if err > worst:
                worst, worst_k = err, k
        check(worst < 1e-12, f"n={n}: max conditioned Gaussian-moment error {worst:.2e} at degree {worst_k}")


def main() -> int:
    test_known_small_rules()
    test_structure()
    test_exactness()
    test_tightness()
    test_normal_moments()
    print()
    if _failures:
        print(f"FAILED: {len(_failures)} check(s) did not pass.")
        return 1
    print("OK: all Gauss-Hermite exactness checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
