"""
Singular Value Decomposition from first principles (one-sided Jacobi).
=====================================================================

Computes a thin SVD  A = U diag(S) V^T  with no third-party linear algebra.

Method: Hestenes' one-sided Jacobi
----------------------------------
For a tall matrix A (m >= n) we orthogonalise its n columns by applying a
sequence of plane (Givens) rotations on the RIGHT:

        A  <-  A * G_1 * G_2 * ...   until the columns are mutually orthogonal.

Each rotation acts on one pair of columns (i, j).  The 2x2 Gram block of those
two columns is

        [ alpha  gamma ]     alpha = a_i . a_i
        [ gamma  beta  ],     beta  = a_j . a_j ,   gamma = a_i . a_j ,

and we choose the rotation angle that zeroes `gamma` (diagonalises the block).
Crucially we read alpha, beta, gamma off the columns by dot products and NEVER
form the full Gram matrix A^T A -- that is what gives one-sided Jacobi its high
relative accuracy: the condition number of A is not squared (Demmel & Veselic,
1992).  After convergence:

        sigma_i = || a_i ||                  (column norms = singular values)
        u_i     = a_i / sigma_i              (normalised columns = left vectors)
        V       = G_1 G_2 ...                (accumulated rotations = right vectors)

Convergence is measured by the relative off-orthogonality
        off(i,j) = |a_i . a_j| / (||a_i|| ||a_j||);
a full sweep over all column pairs that triggers no rotation means every pair is
orthogonal to within _ORTHO_TOL (a small multiple of machine epsilon), and we
stop.  `info["max_off"]` reports the orthogonality actually achieved.

Orientation
-----------
`svd` returns the thin factorisation for ANY shape: a wide matrix is handled by
factoring its transpose, so the engine's sample matrix F (Q x N, Q < N) yields
U in R^{Q x Q} (the shared basis at the nodes) and V in R^{N x Q} (the per-
function coordinates) -- exactly the factors the reduced-basis method consumes.

Only the standard-library `math` module is imported.
"""

from __future__ import annotations

import math

__all__ = ["svd", "reconstruct", "transpose"]

_EPS = 2.220446049250313e-16          # IEEE-754 double machine epsilon
_ORTHO_TOL = 1e-15                    # ~4.5 * _EPS: the orthogonality floor we target
_MAX_SWEEPS = 60                      # one-sided Jacobi converges in well under this


def transpose(A: list[list[float]]) -> list[list[float]]:
    m, n = len(A), len(A[0])
    return [[A[r][c] for r in range(m)] for c in range(n)]


def _dot(u: list[float], v: list[float]) -> float:
    """Kahan-compensated dot product -- keeps the column inner products accurate
    even for long (length-N) columns, protecting the orthogonality test."""
    total = 0.0
    comp = 0.0
    for a, b in zip(u, v):
        y = a * b - comp
        t = total + y
        comp = (t - total) - y
        total = t
    return total


def _jacobi_tall(A: list[list[float]]):
    """One-sided Jacobi SVD for A with m >= n.

    Returns (U, S, V, info) with A = U diag(S) V^T,
    U: m x n (orthonormal columns), S: length n (descending, >= 0), V: n x n.
    """
    m, n = len(A), len(A[0])

    # Column-major working copy: cols[i] is the i-th column of A (length m).
    cols = [[A[r][i] for r in range(m)] for i in range(n)]
    # Accumulated right rotations, column-major; starts as the identity.
    vcols = [[1.0 if r == i else 0.0 for r in range(n)] for i in range(n)]

    sweeps = 0
    max_off = 0.0
    while sweeps < _MAX_SWEEPS:
        sweeps += 1
        rotated = False
        max_off = 0.0
        for i in range(n - 1):
            ci, vi = cols[i], vcols[i]
            for j in range(i + 1, n):
                cj, vj = cols[j], vcols[j]
                alpha = _dot(ci, ci)
                beta = _dot(cj, cj)
                gamma = _dot(ci, cj)
                if alpha == 0.0 or beta == 0.0:
                    continue
                off = abs(gamma) / math.sqrt(alpha * beta)
                if off > max_off:
                    max_off = off
                if off <= _ORTHO_TOL:
                    continue  # this pair is already orthogonal to machine precision

                # Rotation that diagonalises [[alpha, gamma], [gamma, beta]].
                # Solve t^2 + 2*zeta*t - 1 = 0 for the smaller-magnitude root t.
                zeta = (beta - alpha) / (2.0 * gamma)
                t = math.copysign(1.0, zeta) / (abs(zeta) + math.sqrt(zeta * zeta + 1.0))
                c = 1.0 / math.sqrt(t * t + 1.0)
                s = c * t

                # Apply [new_i, new_j] = [old_i, old_j] * [[c, s], [-s, c]]
                # to the columns of A and (identically) to the rotation record V.
                for k in range(m):
                    xik, xjk = ci[k], cj[k]
                    ci[k] = c * xik - s * xjk
                    cj[k] = s * xik + c * xjk
                for k in range(n):
                    xik, xjk = vi[k], vj[k]
                    vi[k] = c * xik - s * xjk
                    vj[k] = s * xik + c * xjk
                rotated = True

        if not rotated:
            break  # a full sweep with no rotation => columns orthogonal

    converged = not rotated  # the loop exited because the last sweep was clean

    # Singular values are the final column norms; sort descending.
    sigma = [math.sqrt(_dot(cols[i], cols[i])) for i in range(n)]
    order = sorted(range(n), key=lambda i: sigma[i], reverse=True)
    s_sorted = [sigma[i] for i in order]

    U = [[0.0] * n for _ in range(m)]
    V = [[0.0] * n for _ in range(n)]
    for new_col, old in enumerate(order):
        si = s_sorted[new_col]
        col = cols[old]
        if si > 0.0:
            inv = 1.0 / si
            for r in range(m):
                U[r][new_col] = col[r] * inv
        # si == 0: leave the U column zero (thin SVD; unused by the low-rank path)
        vcol = vcols[old]
        for r in range(n):
            V[r][new_col] = vcol[r]

    # Sign canonicalisation: make each U column's largest-magnitude entry positive,
    # flipping the paired V column too (u*sigma*v^T is invariant under a joint flip).
    for c_idx in range(n):
        pivot, pivot_val = 0, 0.0
        for r in range(m):
            av = abs(U[r][c_idx])
            if av > pivot_val:
                pivot_val, pivot = av, r
        if U[pivot][c_idx] < 0.0:
            for r in range(m):
                U[r][c_idx] = -U[r][c_idx]
            for r in range(n):
                V[r][c_idx] = -V[r][c_idx]

    info = {"sweeps": sweeps, "converged": converged, "max_off": max_off}
    return U, s_sorted, V, info


def svd(A: list[list[float]], return_info: bool = False):
    """Thin SVD  A = U diag(S) V^T  for any shape.

    For m >= n: U is m x n, V is n x n.
    For m <  n: U is m x m, V is n x m  (computed via the transpose).
    S has length min(m, n), entries >= 0 in descending order.
    """
    m, n = len(A), len(A[0])
    if m >= n:
        U, S, V, info = _jacobi_tall(A)
    else:
        # A^T is tall (n x m).  A^T = Ua diag(S) Va^T  =>  A = Va diag(S) Ua^T.
        ua, S, va, info = _jacobi_tall(transpose(A))
        U, V = va, ua
    if return_info:
        return U, S, V, info
    return U, S, V


def reconstruct(U: list[list[float]], S: list[float], V: list[list[float]]) -> list[list[float]]:
    """Form U diag(S) V^T.  U is m x k, V is n x k, S has length k."""
    m, k, n = len(U), len(S), len(V)
    out = [[0.0] * n for _ in range(m)]
    for r in range(m):
        ur = U[r]
        for col in range(n):
            vc = V[col]
            acc = 0.0
            for t in range(k):
                acc += ur[t] * S[t] * vc[t]
            out[r][col] = acc
    return out


if __name__ == "__main__":
    demo = [[1.0, 1.0], [0.0, 1.0]]  # singular values are the golden ratio phi, 1/phi
    U, S, V, info = svd(demo, return_info=True)
    print("A = [[1,1],[0,1]]")
    print(f"  singular values : {S}   (expected phi={(5**0.5+1)/2:.6f}, 1/phi={(5**0.5-1)/2:.6f})")
    print(f"  sweeps={info['sweeps']}  converged={info['converged']}  max_off={info['max_off']:.2e}")
    R = reconstruct(U, S, V)
    print(f"  reconstruction  : {R}")
