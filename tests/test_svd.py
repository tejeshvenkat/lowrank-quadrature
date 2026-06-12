"""
Tests for the from-scratch one-sided Jacobi SVD (M3).

    python tests/test_svd.py

Zero third-party dependencies are required.  If NumPy happens to be installed it
is used ONLY as an independent oracle to cross-check the singular values; the
SVD core itself never imports it.

Checks:
1. Reconstruction  U diag(S) V^T == A  for tall, wide, and square matrices.
2. Column orthonormality of U and V (for the nonzero singular values).
3. Singular values are non-negative and sorted descending.
4. Analytic spectra: diagonal matrix, the 2x2 [[1,1],[0,1]] (golden ratio),
   and a rank-1 outer product (one nonzero singular value).
5. The clustered-exponential sample matrix is numerically low rank -- its
   spectrum collapses, which is the premise the reduced-basis method relies on.
6. Convergence diagnostics report machine-precision orthogonality.
"""

from __future__ import annotations

import math
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from svd import svd, reconstruct, transpose  # noqa: E402
from hermite import gauss_hermite  # noqa: E402
from families import ExponentialFamily  # noqa: E402
from sample_matrix import build_sample_matrix  # noqa: E402

_failures: list[str] = []


def check(condition: bool, message: str) -> None:
    print(f"  [{'PASS' if condition else 'FAIL'}] {message}")
    if not condition:
        _failures.append(message)


def rand_matrix(m: int, n: int, rng: random.Random) -> list[list[float]]:
    return [[2.0 * rng.random() - 1.0 for _ in range(n)] for _ in range(m)]


def max_abs_diff(A: list[list[float]], B: list[list[float]]) -> float:
    worst = 0.0
    for ra, rb in zip(A, B):
        for a, b in zip(ra, rb):
            worst = max(worst, abs(a - b))
    return worst


def column_gram_error(M: list[list[float]], S: list[float], rtol: float) -> float:
    """max | (M^T M)_{pq} - delta_pq |  over columns with nonzero singular value."""
    rows = len(M)
    k = len(M[0])
    s0 = S[0] if S else 0.0
    worst = 0.0
    for p in range(k):
        if S[p] <= rtol * s0:  # skip null directions (column may be exactly zero)
            continue
        for q in range(k):
            if S[q] <= rtol * s0:
                continue
            dot = sum(M[r][p] * M[r][q] for r in range(rows))
            target = 1.0 if p == q else 0.0
            worst = max(worst, abs(dot - target))
    return worst


def test_reconstruction_and_orthogonality() -> None:
    print("reconstruction + orthonormality across shapes:")
    rng = random.Random(2024)
    shapes = [(3, 3), (5, 3), (3, 5), (8, 4), (4, 8), (10, 2), (2, 10), (6, 6)]
    for (m, n) in shapes:
        A = rand_matrix(m, n, rng)
        U, S, V, info = svd(A, return_info=True)
        rec = reconstruct(U, S, V)
        err = max_abs_diff(A, rec)
        check(err < 1e-12, f"{m}x{n}: reconstruction max error {err:.2e} "
                           f"(sweeps={info['sweeps']}, max_off={info['max_off']:.1e})")
        check(all(S[t] >= -1e-15 for t in range(len(S))), f"{m}x{n}: singular values non-negative")
        check(all(S[t] >= S[t + 1] - 1e-15 for t in range(len(S) - 1)), f"{m}x{n}: S sorted descending")
        u_orth = column_gram_error(U, S, 1e-12)
        v_orth = column_gram_error(V, S, 1e-12)
        check(u_orth < 1e-11, f"{m}x{n}: U columns orthonormal (max dev {u_orth:.1e})")
        check(v_orth < 1e-11, f"{m}x{n}: V columns orthonormal (max dev {v_orth:.1e})")


def test_analytic_spectra() -> None:
    print("analytic singular values:")
    # (a) diagonal matrix -> |diagonal| sorted descending
    diag = [3.0, -5.0, 0.5, 2.0]
    A = [[diag[i] if i == j else 0.0 for j in range(4)] for i in range(4)]
    _, S, _, _ = svd(A, return_info=True)
    expected = sorted((abs(d) for d in diag), reverse=True)
    err = max(abs(s - e) for s, e in zip(S, expected))
    check(err < 1e-13, f"diagonal: singular values match |diag| (max err {err:.2e})")

    # (b) 2x2 [[1,1],[0,1]] -> golden ratio phi and 1/phi
    phi = (math.sqrt(5.0) + 1.0) / 2.0
    _, S2, _, _ = svd([[1.0, 1.0], [0.0, 1.0]], return_info=True)
    err2 = max(abs(S2[0] - phi), abs(S2[1] - 1.0 / phi))
    check(err2 < 1e-13, f"[[1,1],[0,1]]: singular values are phi, 1/phi (max err {err2:.2e})")

    # (c) rank-1 outer product u v^T -> exactly one nonzero singular value ||u|| ||v||
    u = [1.0, 2.0, -2.0]
    v = [3.0, 0.0, 4.0, -1.0]
    A3 = [[u[i] * v[j] for j in range(len(v))] for i in range(len(u))]
    _, S3, _, _ = svd(A3, return_info=True)
    norm_u = math.sqrt(sum(x * x for x in u))
    norm_v = math.sqrt(sum(x * x for x in v))
    check(abs(S3[0] - norm_u * norm_v) < 1e-12, f"rank-1: leading sigma = ||u||||v|| ({S3[0]:.6f})")
    check(all(s < 1e-12 for s in S3[1:]), f"rank-1: remaining singular values ~0 (max {max(S3[1:]):.2e})")


def test_low_rank_sample_matrix() -> None:
    print("clustered-exponential sample matrix is numerically low rank:")
    nodes, _ = gauss_hermite(24)
    rng = random.Random(7)
    a = [1.0 + 0.25 * (rng.random() - 0.5) for _ in range(200)]  # tight cluster
    fam = ExponentialFamily(a)
    F, _ = build_sample_matrix(fam, nodes)  # 24 x 200 (wide)
    U, S, V, info = svd(F, return_info=True)
    rec = reconstruct(U, S, V)
    err = max_abs_diff(F, rec)
    check(err < 1e-10, f"24x200 sample matrix reconstruction error {err:.2e}")
    # spectrum must collapse: report decay and assert strong compressibility
    ratios = [S[t] / S[0] for t in range(len(S))]
    print("    sigma_k / sigma_0 :  " + "  ".join(f"{r:.1e}" for r in ratios[:12]))
    check(ratios[6] < 1e-6, f"sigma_6/sigma_0 = {ratios[6]:.2e} (< 1e-6: family compresses to ~6 modes)")
    check(ratios[-1] < 1e-12, f"sigma_last/sigma_0 = {ratios[-1]:.2e} (numerically rank-deficient)")
    check(info["converged"], f"Jacobi converged (sweeps={info['sweeps']}, max_off={info['max_off']:.1e})")


def test_numpy_cross_check() -> None:
    print("optional NumPy cross-check of singular values:")
    try:
        import numpy as np  # noqa: F401
    except ImportError:
        check(True, "numpy not installed -- cross-check skipped (core is numpy-free)")
        return
    rng = random.Random(99)
    worst = 0.0
    for (m, n) in [(7, 4), (4, 7), (6, 6)]:
        A = rand_matrix(m, n, rng)
        _, S, _ = svd(A)
        ref = list(np.linalg.svd(np.array(A), compute_uv=False))
        worst = max(worst, max(abs(s - r) for s, r in zip(S, ref)))
    check(worst < 1e-12, f"singular values match numpy.linalg.svd to {worst:.2e}")


def main() -> int:
    test_reconstruction_and_orthogonality()
    test_analytic_spectra()
    test_low_rank_sample_matrix()
    test_numpy_cross_check()
    print()
    if _failures:
        print(f"FAILED: {len(_failures)} check(s) did not pass.")
        return 1
    print("OK: all M3 SVD checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
