"""
Sobol low-discrepancy sequence and quasi-Monte-Carlo integration, from scratch.
==============================================================================

A Sobol sequence fills [0, 1)^d far more evenly than pseudo-random points: its
star discrepancy is O((log N)^d / N) versus O(N^{-1/2}) for Monte Carlo, so QMC
integration converges close to O(1/N) instead of O(1/sqrt N) for functions of
bounded variation (Koksma-Hlawka).

Construction (Sobol / Antonov-Saleev Gray-code):
  * Each dimension has a set of direction numbers V[k] (32-bit), built from a
    primitive polynomial and odd initial direction integers (Joe-Kuo data below).
  * Point i is obtained from point i-1 by a single XOR with V[c], where c is the
    position of the rightmost zero bit of i-1 (the Gray-code trick), so the whole
    sequence is generated in O(d) per point with integer XORs only.

An optional random digital shift (Cranley-Patterson) gives randomized QMC for
error bars and avoids the origin point.

Only the standard-library `math` and `random` modules are used.
"""

from __future__ import annotations

import math
import random

__all__ = ["sobol_sequence", "normal_ppf", "qmc_mean", "qmc_gaussian_mean", "MAX_DIM"]

_W = 32  # word length in bits

# Joe-Kuo direction-number initialisation: dimension -> (s, a, [m_1..m_s])
# s = degree of the primitive polynomial, a = its inner coefficient bits,
# m = odd initial direction integers. Dimension 1 is the van der Corput basis.
_SOBOL_INIT = {
    2:  (1, 0,  [1]),
    3:  (2, 1,  [1, 3]),
    4:  (3, 1,  [1, 3, 1]),
    5:  (3, 2,  [1, 1, 1]),
    6:  (4, 1,  [1, 1, 3, 3]),
    7:  (4, 4,  [1, 3, 5, 13]),
    8:  (5, 2,  [1, 1, 5, 5, 17]),
    9:  (5, 4,  [1, 1, 5, 5, 5]),
    10: (5, 7,  [1, 1, 7, 11, 13]),
    11: (5, 11, [1, 1, 5, 1, 1]),
    12: (5, 13, [1, 3, 5, 5, 5]),
    13: (6, 1,  [1, 1, 1, 11, 7, 9]),
}
MAX_DIM = max(_SOBOL_INIT) + 0  # dimension 1 is implicit; highest table entry is 13


def _direction_numbers(d: int, length: int):
    """V[j][k] for dimension j (0-indexed) and direction index k (0-indexed)."""
    v = [[0] * length for _ in range(d)]
    for k in range(length):                       # dimension 1: m_k = 1
        v[0][k] = 1 << (_W - 1 - k)
    for j in range(1, d):
        s, a, m = _SOBOL_INIT[j + 1]
        upto = min(length, s)
        for k in range(upto):
            v[j][k] = m[k] << (_W - 1 - k)
        for k in range(s, length):
            val = v[j][k - s] ^ (v[j][k - s] >> s)
            for i in range(1, s):
                if (a >> (s - 1 - i)) & 1:
                    val ^= v[j][k - i]
            v[j][k] = val
    return v


def sobol_sequence(d: int, n: int, scramble_seed: int | None = None):
    """First n points of the d-dimensional Sobol sequence in [0, 1)^d.

    With scramble_seed set, a random per-dimension digital shift is XORed in
    (randomized QMC); without it the (unshifted) sequence starts at the origin.
    """
    if not (1 <= d <= MAX_DIM):
        raise ValueError(f"dimension must be in 1..{MAX_DIM}")
    if n < 1:
        return []
    length = max(1, (n - 1).bit_length()) + 1
    v = _direction_numbers(d, length)
    mask = (1 << _W) - 1
    inv = 1.0 / (1 << _W)

    shift = [0] * d
    if scramble_seed is not None:
        rng = random.Random(scramble_seed)
        shift = [rng.getrandbits(_W) for _ in range(d)]

    state = [0] * d
    points = []
    for i in range(n):
        if i > 0:
            c = 0
            val = i - 1
            while val & 1:
                val >>= 1
                c += 1
            for j in range(d):
                state[j] ^= v[j][c]
        points.append([((state[j] ^ shift[j]) & mask) * inv for j in range(d)])
    return points


def qmc_mean(f, d: int, n: int, scramble_seed: int | None = None) -> float:
    """QMC estimate of the mean of f over the unit cube [0, 1)^d."""
    pts = sobol_sequence(d, n, scramble_seed)
    return math.fsum(f(p) for p in pts) / n


# --- Inverse standard-normal CDF (Acklam), for mapping QMC to Gaussian space --- #
_A = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
      1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
_B = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
      6.680131188771972e+01, -1.328068155288572e+01]
_C = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
      -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00]
_D = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
      3.754408661907416e+00]


def normal_ppf(p: float) -> float:
    """Inverse standard-normal CDF (Acklam's rational approximation, |err| < 1.2e-9)."""
    p = min(max(p, 1e-15), 1.0 - 1e-15)
    plow, phigh = 0.02425, 1.0 - 0.02425
    if p < plow:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((_C[0] * q + _C[1]) * q + _C[2]) * q + _C[3]) * q + _C[4]) * q + _C[5]) / \
               ((((_D[0] * q + _D[1]) * q + _D[2]) * q + _D[3]) * q + 1.0)
    if p <= phigh:
        q = p - 0.5
        r = q * q
        return (((((_A[0] * r + _A[1]) * r + _A[2]) * r + _A[3]) * r + _A[4]) * r + _A[5]) * q / \
               (((((_B[0] * r + _B[1]) * r + _B[2]) * r + _B[3]) * r + _B[4]) * r + 1.0)
    q = math.sqrt(-2.0 * math.log(1.0 - p))
    return -(((((_C[0] * q + _C[1]) * q + _C[2]) * q + _C[3]) * q + _C[4]) * q + _C[5]) / \
           ((((_D[0] * q + _D[1]) * q + _D[2]) * q + _D[3]) * q + 1.0)


def qmc_gaussian_mean(f, d: int, n: int, scramble_seed: int = 0) -> float:
    """QMC estimate of E[f(Y)] for Y ~ N(0, I_d): map Sobol points through the
    inverse normal CDF, then average. (Randomized to avoid the origin.)"""
    pts = sobol_sequence(d, n, scramble_seed)
    total = math.fsum(f([normal_ppf(u) for u in p]) for p in pts)
    return total / n
