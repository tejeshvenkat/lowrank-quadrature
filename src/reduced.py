"""
Reduced-basis quadrature: the low-rank recombination path.
=========================================================

Given the n-point rule (nodes x_j, weights w_j) and a correlated family of
functions, we exploit the fact that the sample matrix F (F[j][i] = f_i(x_j)) is
numerically low rank (its spectrum collapses -- see tests/test_svd.py).

Two routes are implemented.

(1) SVD-projection  --  `svd_reduced_integrals`
    Truncate the SVD of F at rank r and integrate via
        I ~= F_r^T w = V_r diag(S_r) (U_r^T w).
    The expensive shared part, U_r^T w (integrating the r basis modes), is done
    once; the per-function work is the V_r recombination.  This route still
    *evaluates* all N functions at all Q nodes (it needs F), so its value is
    twofold: it is the exact realisation of Theorem 2, whose error is bounded by
    sigma_{r+1} ||w||, and it is the bridge that the evaluation-saving route (2)
    is validated against.

(2) Empirical Interpolation Method (EIM)  --  `ReducedModel`
    Build the reduced basis U_r from a small TRAINING subset of functions, then
    greedily choose r "magic" node indices p_1..p_r and an interpolation basis
    q_1..q_r with the defining property that the interpolation matrix
        B[l][k] = q_k(x_{p_l})
    is UNIT LOWER TRIANGULAR.  Any further function g is then integrated from
    only its r magic-point values:
        solve   B c = ( g(x_{p_1}), ..., g(x_{p_r}) )      (forward substitution)
        return  sum_k c_k * Jhat_k ,    Jhat_k = sum_j w_j q_k(x_j)  (precomputed once).
    Cost per function: r evaluations + O(r^2) flops, versus Q evaluations for the
    naive baseline -- an evaluation speedup of ~ Q / r.

    Error model (made rigorous in M5): the EIM interpolation error obeys
        || g - I_r[g] ||  <=  (1 + Lambda_r) * inf_{v in span(U_r)} || g - v ||,
    where the Lebesgue constant Lambda_r is kept small by the greedy max-residual
    point selection, and the best-approximation term is governed by sigma_{r+1}.

Zero dependencies beyond `math`, our from-scratch `svd`, and the audited
`EvalCounter` from `sample_matrix`.
"""

from __future__ import annotations

import math

from svd import svd
from sample_matrix import EvalCounter

__all__ = [
    "ReducedModel",
    "build_reduced_model",
    "integrate_family_eim",
    "svd_reduced_integrals",
]


def _argmax_abs(vec: list[float]) -> int:
    best, best_val = 0, -1.0
    for j, x in enumerate(vec):
        a = x if x >= 0.0 else -x
        if a > best_val:
            best_val, best = a, j
    return best


def _solve_unit_lower(b_matrix: list[list[float]], rhs: list[float]) -> list[float]:
    """Forward substitution for a UNIT lower-triangular system B c = rhs.

    Only the strictly-lower entries B[l][k] (k < l) are used; the diagonal is
    taken to be exactly 1 (the EIM normalisation guarantees q_l(x_{p_l}) = 1),
    and any tiny above-diagonal round-off is ignored by construction.
    """
    r = len(rhs)
    c = [0.0] * r
    for l in range(r):
        acc = rhs[l]
        row = b_matrix[l]
        for k in range(l):
            acc -= row[k] * c[k]
        c[l] = acc
    return c


def _build_eim(basis: list[list[float]]):
    """Greedy Empirical Interpolation Method.

    Input: basis = [u_1, ..., u_r], each a vector of length Q (the columns of
    U_r, i.e. the reduced basis sampled on the Q quadrature nodes), ordered by
    decreasing singular value.

    Returns (points, qbasis, B):
      points  : the r magic node indices p_1..p_r (distinct)
      qbasis  : the interpolation basis q_1..q_r (each length Q), q_k(x_{p_k}) = 1
      B       : r x r unit lower-triangular matrix, B[l][k] = q_k(x_{p_l})
    """
    r = len(basis)
    q = len(basis[0])
    points: list[int] = []
    qbasis: list[list[float]] = []

    for m in range(r):
        u = basis[m]
        if m == 0:
            residual = list(u)
        else:
            # Interpolate u at the existing m magic points, then take the residual.
            rhs = [u[points[l]] for l in range(m)]
            b_sub = [[qbasis[k][points[l]] for k in range(m)] for l in range(m)]
            coeffs = _solve_unit_lower(b_sub, rhs)
            residual = list(u)
            for k in range(m):
                ck = coeffs[k]
                if ck != 0.0:
                    qk = qbasis[k]
                    for j in range(q):
                        residual[j] -= ck * qk[j]

        p = _argmax_abs(residual)
        pivot = residual[p]
        scale = max((abs(x) for x in u), default=1.0) or 1.0
        if abs(pivot) <= 1e-13 * scale:
            raise ValueError(
                f"EIM: basis vector {m} is numerically dependent (pivot {pivot:.2e}); "
                f"requested rank exceeds the numerical rank -- lower it."
            )
        points.append(p)
        qbasis.append([residual[j] / pivot for j in range(q)])

    b_full = [[qbasis[k][points[l]] for k in range(r)] for l in range(r)]
    return points, qbasis, b_full


class ReducedModel:
    """An EIM reduced-order model: integrate any family member from r evaluations."""

    def __init__(self, nodes, weights, qbasis, points, b_matrix, basis_integrals,
                 singular_values, rank):
        self.nodes = nodes
        self.weights = weights
        self.qbasis = qbasis
        self.points = points
        self.b_matrix = b_matrix
        self.basis_integrals = basis_integrals          # Jhat_k = sum_j w_j q_k(x_j)
        self.singular_values = singular_values
        self.rank = rank
        self.magic_indices = points
        self.magic_nodes = [nodes[p] for p in points]    # where to sample a new function

    @classmethod
    def from_sample_matrix(cls, f_train, nodes, weights, rank=None, tol=1e-10):
        """Build the model from a training sample matrix F_train (Q x N_train).

        If `rank` is given it is used (clamped to the available rank); otherwise
        r is the number of singular values above `tol` * sigma_0.
        """
        u_mat, s_vals, _ = svd(f_train)
        full = len(s_vals)
        if rank is None:
            s0 = s_vals[0] if s_vals and s_vals[0] > 0 else 1.0
            r = sum(1 for s in s_vals if s > tol * s0)
            r = max(1, min(r, full))
        else:
            r = max(1, min(rank, full))

        q = len(u_mat)  # number of nodes
        basis = [[u_mat[j][k] for j in range(q)] for k in range(r)]  # r columns, length Q
        points, qbasis, b_matrix = _build_eim(basis)
        basis_integrals = [
            sum(weights[j] * qbasis[k][j] for j in range(len(weights)))
            for k in range(r)
        ]
        return cls(nodes, weights, qbasis, points, b_matrix, basis_integrals, s_vals, r)

    def integrate(self, point_values: list[float]) -> float:
        """Integrate one function from its r magic-point values."""
        coeffs = _solve_unit_lower(self.b_matrix, point_values)
        return sum(coeffs[k] * self.basis_integrals[k] for k in range(self.rank))


def build_reduced_model(family, nodes, weights, train_indices, rank=None, tol=1e-10):
    """Convenience: evaluate a training subset, build the EIM model.

    Returns (model, setup_n_eval) where setup_n_eval = Q * |train_indices| is the
    one-time cost of forming the training sample matrix (audited).
    """
    counter = EvalCounter(family)
    q = len(nodes)
    f_train = [[counter.evaluate(i, nodes[j]) for i in train_indices] for j in range(q)]
    model = ReducedModel.from_sample_matrix(f_train, nodes, weights, rank=rank, tol=tol)
    return model, counter.count


def integrate_family_eim(family, model: ReducedModel, indices=None):
    """Integrate functions `indices` of `family` via the EIM model.

    Each function costs exactly `model.rank` evaluations (at the magic nodes).
    Returns (integrals, n_eval) with n_eval = rank * len(indices).
    """
    if indices is None:
        indices = list(range(family.n_functions))
    counter = EvalCounter(family)
    magic_nodes = model.magic_nodes
    integrals = []
    for i in indices:
        values = [counter.evaluate(i, x) for x in magic_nodes]
        integrals.append(model.integrate(values))
    return integrals, counter.count


def svd_reduced_integrals(f_matrix, weights, rank):
    """SVD-projection integrals: I ~= V_r diag(S_r) (U_r^T w).

    f_matrix is the full Q x N sample matrix.  Returns (integrals, singular_values).
    Error is bounded by sigma_{rank} * ||w||_2 (Theorem 2); see tests/M5.
    """
    u_mat, s_vals, v_mat = svd(f_matrix)
    q = len(weights)
    n = len(v_mat)
    r = min(rank, len(s_vals))
    # t = U_r^T w  (integrate the r basis modes, once)
    t = [sum(u_mat[j][k] * weights[j] for j in range(q)) for k in range(r)]
    st = [s_vals[k] * t[k] for k in range(r)]
    # I_hat = V_r st  (per-function recombination)
    integrals = [sum(v_mat[i][k] * st[k] for k in range(r)) for i in range(n)]
    return integrals, s_vals


if __name__ == "__main__":
    import sys
    import os
    sys.path.insert(0, os.path.dirname(__file__))
    from hermite import gauss_hermite
    from families import ExponentialFamily
    import random

    nodes, weights = gauss_hermite(32)
    rng = random.Random(1)
    a = [1.0 + 0.25 * (rng.random() - 0.5) for _ in range(2000)]
    fam = ExponentialFamily(a)

    train = list(range(0, 2000, 50))  # 40 training functions
    model, setup = build_reduced_model(fam, nodes, weights, train, tol=1e-10)
    eim_vals, eim_eval = integrate_family_eim(fam, model)

    worst = max(abs(eim_vals[i] - fam.exact_integral(i)) / abs(fam.exact_integral(i))
                for i in range(fam.n_functions))
    naive_eval = fam.n_functions * len(nodes)
    print(f"rank r              : {model.rank}  (magic nodes {sorted(model.magic_indices)})")
    print(f"max relative error  : {worst:.2e}")
    print(f"naive evaluations   : {naive_eval}")
    print(f"EIM evaluations     : setup {setup} + online {eim_eval} = {setup + eim_eval}")
    print(f"evaluation speedup  : {naive_eval / (setup + eim_eval):.2f}x "
          f"(online-only {naive_eval / eim_eval:.2f}x ~ Q/r = {len(nodes) / model.rank:.2f})")
