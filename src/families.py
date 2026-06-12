"""
Parameterized function families to integrate against the weight exp(-x^2).
=========================================================================

A FunctionFamily is a collection of N functions  f_0, ..., f_{N-1}  sharing a
common structure, indexed by a parameter.  This is the object the engine
integrates: we want all N integrals

        I_i = integral exp(-x^2) f_i(x) dx ,   i = 0 .. N-1.

Each family can optionally provide `exact_integral(i)` (a closed form) so the
whole pipeline can be validated end-to-end against ground truth.

Two families are provided:

* PolynomialFamily  -- exactly integrable by an n-point Gauss-Hermite rule when
  every degree is <= 2n-1 (Theorem 0).  Used as the exactness oracle.

* ExponentialFamily -- f_i(x) = exp(a_i x), with the closed form
        integral exp(-x^2) exp(a x) dx = sqrt(pi) * exp(a^2 / 4)
  (complete the square).  Smooth, strictly positive (well conditioned), and
  -- crucially for later milestones -- NUMERICALLY LOW RANK when the a_i are
  clustered, because exp(a x) = sum_k (a^k / k!) x^k means the sample matrix's
  columns all live near the span of a few low-degree monomials.  This is the
  correlated family whose redundancy the reduced-basis method (M4/M5) exploits.

Zero dependencies beyond the standard-library `math` module and our own
`hermite.weight_moment`.
"""

from __future__ import annotations

import math

from hermite import weight_moment

__all__ = ["FunctionFamily", "PolynomialFamily", "ExponentialFamily"]


class FunctionFamily:
    """Abstract base: a family of N scalar functions of a real variable."""

    name = "family"

    @property
    def n_functions(self) -> int:
        raise NotImplementedError

    def evaluate(self, i: int, x: float) -> float:
        """Return f_i(x).  This is the unit of computational cost we count."""
        raise NotImplementedError

    def exact_integral(self, i: int) -> float | None:
        """Closed-form integral of exp(-x^2) f_i(x), or None if unknown."""
        return None


class PolynomialFamily(FunctionFamily):
    """f_i(x) = sum_k coeffs[i][k] * x^k   (coefficients in ascending degree)."""

    name = "polynomial"

    def __init__(self, coeffs: list[list[float]]):
        if not coeffs:
            raise ValueError("need at least one function")
        self._coeffs = [list(row) for row in coeffs]

    @property
    def n_functions(self) -> int:
        return len(self._coeffs)

    def evaluate(self, i: int, x: float) -> float:
        # Horner's method: numerically stable, one mul + one add per degree.
        c = self._coeffs[i]
        acc = 0.0
        for k in range(len(c) - 1, -1, -1):
            acc = acc * x + c[k]
        return acc

    def exact_integral(self, i: int) -> float:
        c = self._coeffs[i]
        return sum(c[k] * weight_moment(k) for k in range(len(c)))


class ExponentialFamily(FunctionFamily):
    """f_i(x) = exp(a_i * x).  Correlated and (for clustered a_i) low rank."""

    name = "exponential"

    def __init__(self, a: list[float]):
        if not a:
            raise ValueError("need at least one function")
        self._a = list(a)

    @property
    def n_functions(self) -> int:
        return len(self._a)

    def evaluate(self, i: int, x: float) -> float:
        return math.exp(self._a[i] * x)

    def exact_integral(self, i: int) -> float:
        a = self._a[i]
        return math.sqrt(math.pi) * math.exp(a * a / 4.0)
