"""
Gauss-Hermite quadrature from first principles (Golub-Welsch).
=============================================================

Goal
----
Compute nodes {x_j} and weights {w_j} such that, for the physicists' weight
w(x) = exp(-x^2) on the real line,

        / +inf                            n
        |       exp(-x^2) f(x) dx   ~=   sum  w_j f(x_j)
        / -inf                           j=1

with EXACT equality whenever f is a polynomial of degree <= 2n - 1
(Theorem 0 in the project README).

Golub-Welsch in one paragraph
-----------------------------
The monic orthogonal polynomials for the weight exp(-x^2) obey a three-term
recurrence

        p_{k+1}(x) = (x - alpha_k) p_k(x) - beta_k p_{k-1}(x).

For the (symmetric) Hermite weight the recurrence coefficients are, from
H_{k+1} = 2x H_k - 2k H_{k-1} rescaled to monic form,

        alpha_k = 0           (diagonal: zero, because the weight is even)
        beta_k  = k / 2       (k = 1, 2, ..., n-1).

Golub & Welsch (1969) observed that the n nodes are exactly the eigenvalues of
the symmetric tridiagonal Jacobi matrix

        J = | alpha_0   sqrt(beta_1)                              |
            | sqrt(b_1)   alpha_1    sqrt(beta_2)                 |
            |              sqrt(b_2)   alpha_2     ...             |
            |                            ...        sqrt(b_{n-1}) |
            |                          sqrt(b_{n-1})   alpha_{n-1}|

and that the weight attached to node x_j is

        w_j = mu_0 * ( v_j[0] )^2,

where v_j is the *normalized* eigenvector of J for eigenvalue x_j, v_j[0] is its
first component, and mu_0 = integral of the weight = sqrt(pi) for exp(-x^2).

Only the first component of each eigenvector is needed, so we accumulate just the
first row of the eigenvector matrix during the QL sweep (the classic
Golub-Welsch space optimization).

Zero-dependency note
--------------------
The only import is the standard-library `math` module (sqrt, pi, copysign).
The symmetric-tridiagonal eigensolver below is a hand-written implicit-shift QL
iteration -- no numpy.linalg, no LAPACK, no SciPy, no quadrature package.
"""

from __future__ import annotations

import math

__all__ = [
    "gauss_hermite",
    "gauss_hermite_normal",
    "integrate",
    "weight_moment",
]


# --------------------------------------------------------------------------- #
#  Stable Euclidean length  sqrt(a^2 + b^2)  (the "pythag" subroutine of QL).  #
#  Written out to avoid overflow in a^2 + b^2 and to keep the kernel explicit. #
# --------------------------------------------------------------------------- #
def _hypot(a: float, b: float) -> float:
    a, b = abs(a), abs(b)
    if a > b:
        t = b / a
        return a * math.sqrt(1.0 + t * t)
    if b == 0.0:
        return 0.0
    t = a / b
    return b * math.sqrt(1.0 + t * t)


# --------------------------------------------------------------------------- #
#  Implicit-shift QL for a symmetric tridiagonal matrix.                       #
#                                                                              #
#  Input  d[0..n-1] : diagonal entries (here all zero for Hermite)            #
#         e[0..n-1] : off-diagonal entries, e[i] couples rows i and i+1 for    #
#                     i = 0..n-2; e[n-1] is a zero pad.                        #
#  Both arrays are overwritten. On return d holds the eigenvalues (unsorted)   #
#  and q0 holds the first component of each corresponding unit eigenvector.    #
#                                                                              #
#  This is the standard Wilkinson-shifted QL sweep (cf. EISPACK imtql2 /       #
#  Numerical Recipes `tqli`), specialized to accumulate only the first row of  #
#  the eigenvector matrix -- which is all Golub-Welsch requires.              #
# --------------------------------------------------------------------------- #
def _ql_eigen_first_row(d: list[float], e: list[float]) -> tuple[list[float], list[float]]:
    n = len(d)
    # q0 = first row of the identity = first row of the (accumulated) eigenvectors.
    q0 = [0.0] * n
    q0[0] = 1.0

    for l in range(n):
        iterations = 0
        while True:
            # Locate the smallest m >= l for which the sub-block decouples,
            # i.e. e[m] is negligible relative to its neighbouring diagonals.
            m = l
            while m < n - 1:
                dd = abs(d[m]) + abs(d[m + 1])
                if abs(e[m]) + dd == dd:  # e[m] adds nothing at machine precision
                    break
                m += 1

            if m == l:
                break  # eigenvalue l has converged

            iterations += 1
            if iterations > 50:
                raise RuntimeError("QL iteration failed to converge")

            # Wilkinson shift, formed from the trailing 2x2 corner.
            g = (d[l + 1] - d[l]) / (2.0 * e[l])
            r = _hypot(g, 1.0)
            g = d[m] - d[l] + e[l] / (g + math.copysign(r, g))

            s = 1.0
            c = 1.0
            p = 0.0
            decoupled = False

            # Chase the bulge from m-1 down to l with a sequence of Givens rotations.
            for i in range(m - 1, l - 1, -1):
                f = s * e[i]
                b = c * e[i]
                r = _hypot(f, g)
                e[i + 1] = r
                if r == 0.0:
                    d[i + 1] -= p
                    e[m] = 0.0
                    decoupled = True
                    break
                s = f / r
                c = g / r
                g = d[i + 1] - p
                r = (d[i] - g) * s + 2.0 * c * b
                p = s * r
                d[i + 1] = g + p
                g = c * r - b
                # Apply the same rotation to the first row of the eigenvectors.
                f = q0[i + 1]
                q0[i + 1] = s * q0[i] + c * f
                q0[i] = c * q0[i] - s * f

            if decoupled:
                continue
            d[l] -= p
            e[l] = g
            e[m] = 0.0
            # loop again to re-test convergence of eigenvalue l

    return d, q0


# --------------------------------------------------------------------------- #
#  Public API                                                                  #
# --------------------------------------------------------------------------- #
def gauss_hermite(n: int) -> tuple[list[float], list[float]]:
    """
    n-point Gauss-Hermite rule for the physicists' weight exp(-x^2).

    Returns (nodes, weights), sorted by ascending node, such that
        sum_j weights[j] * f(nodes[j])  ~=  integral exp(-x^2) f(x) dx
    with exact equality for every polynomial f of degree <= 2n - 1.
    """
    if n < 1:
        raise ValueError("n must be >= 1")

    mu0 = math.sqrt(math.pi)  # integral of exp(-x^2) over the real line

    # Jacobi matrix: zero diagonal, off-diagonal sqrt(beta_k) = sqrt(k/2).
    d = [0.0] * n
    e = [0.0] * n
    for k in range(1, n):
        e[k - 1] = math.sqrt(k / 2.0)
    # e[n-1] stays 0 (pad)

    eigenvalues, first_components = _ql_eigen_first_row(d, e)

    nodes_weights = [
        (eigenvalues[j], mu0 * first_components[j] * first_components[j])
        for j in range(n)
    ]
    nodes_weights.sort(key=lambda nw: nw[0])

    nodes = [nw[0] for nw in nodes_weights]
    weights = [nw[1] for nw in nodes_weights]
    return nodes, weights


def gauss_hermite_normal(n: int) -> tuple[list[float], list[float]]:
    """
    n-point Gauss-Hermite rule transformed for the standard-normal density
    phi(y) = (1/sqrt(2*pi)) exp(-y^2/2), i.e. for computing E[f(Y)], Y ~ N(0,1):

        sum_j weights[j] * f(nodes[j])  ~=  E[ f(Y) ].

    Derivation: substitute y = sqrt(2) x into the exp(-x^2) rule, giving
        nodes_j   = sqrt(2) * x_j
        weights_j = w_j / sqrt(pi).
    Exact for polynomials of degree <= 2n - 1 against the Gaussian density.
    """
    x, w = gauss_hermite(n)
    root2 = math.sqrt(2.0)
    inv_sqrt_pi = 1.0 / math.sqrt(math.pi)
    nodes = [root2 * xj for xj in x]
    weights = [wj * inv_sqrt_pi for wj in w]
    return nodes, weights


def integrate(f, nodes: list[float], weights: list[float]) -> float:
    """Apply a quadrature rule: sum_j weights[j] * f(nodes[j])."""
    total = 0.0
    for xj, wj in zip(nodes, weights):
        total += wj * f(xj)
    return total


def weight_moment(k: int) -> float:
    """Closed form of the k-th moment of the weight: integral x^k exp(-x^2) dx.

    Odd k -> 0.  Even k = 2m -> (2m-1)!! * sqrt(pi) / 2^m.  Used by analytically
    integrable function families to provide ground-truth integrals.
    """
    if k % 2 == 1:
        return 0.0
    m = k // 2
    double_fact = 1.0
    for j in range(1, 2 * m, 2):  # 1 * 3 * ... * (2m-1); empty product = 1 for m=0
        double_fact *= j
    return double_fact * math.sqrt(math.pi) / (2.0 ** m)


if __name__ == "__main__":
    # Small demonstration table.
    for npts in (1, 2, 3, 5):
        x, w = gauss_hermite(npts)
        print(f"\nn = {npts}")
        print(f"  sum of weights = {sum(w):.15f}   (should be sqrt(pi) = {math.sqrt(math.pi):.15f})")
        for xj, wj in zip(x, w):
            print(f"  node {xj:+.15f}   weight {wj:.15f}")
