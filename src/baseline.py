"""
Naive sequential baseline and its batched-matvec twin.
======================================================

These are the honest reference points the reduced-basis engine must beat.

* naive_sequential -- integrate each function independently,
        I_i = sum_j w[j] * f_i(x_j),
  materialising nothing.  This is exactly how a quant would do it without the
  transformation: N independent Q-node quadratures, N*Q evaluations total.

* batched_matvec -- build the sample matrix F once, then form I = F^T w.
  The flop and evaluation counts are IDENTICAL to the naive version; the only
  difference is that evaluation (building F) is separated from integration (the
  matvec).  That separation is the structural seam the reduced-basis method
  exploits in M4: it replaces the dense F by low-rank factors U_r, V_r so the
  per-function work drops from Q to r.  Keeping this baseline makes the eventual
  speedup an apples-to-apples comparison on the same code path.

Both report an IntegrationStats with the audited evaluation count and wall time.
Evaluation count is the machine-independent metric; wall time is reported too,
with the caveat that this reference path is deliberately plain Python.
"""

from __future__ import annotations

import time

from sample_matrix import EvalCounter, build_sample_matrix

__all__ = ["IntegrationStats", "naive_sequential", "batched_matvec"]


class IntegrationStats:
    def __init__(self, n_eval: int, seconds: float, method: str, n_funcs: int, n_nodes: int):
        self.n_eval = n_eval
        self.seconds = seconds
        self.method = method
        self.n_funcs = n_funcs
        self.n_nodes = n_nodes

    @property
    def evals_per_sec(self) -> float:
        return self.n_eval / self.seconds if self.seconds > 0 else float("inf")

    def __repr__(self) -> str:
        return (
            f"IntegrationStats(method={self.method!r}, N={self.n_funcs}, Q={self.n_nodes}, "
            f"n_eval={self.n_eval}, seconds={self.seconds:.6f}, "
            f"evals_per_sec={self.evals_per_sec:.3e})"
        )


def naive_sequential(family, nodes: list[float], weights: list[float]):
    """Independent Q-node quadrature for each of the N functions."""
    counter = EvalCounter(family)
    n = family.n_functions
    q = len(nodes)
    integrals = [0.0] * n
    t0 = time.perf_counter()
    for i in range(n):
        acc = 0.0
        for j in range(q):
            acc += weights[j] * counter.evaluate(i, nodes[j])
        integrals[i] = acc
    elapsed = time.perf_counter() - t0
    return integrals, IntegrationStats(counter.count, elapsed, "naive_sequential", n, q)


def batched_matvec(family, nodes: list[float], weights: list[float]):
    """Materialise F (Q x N), then I = F^T w.  Same evaluations as naive."""
    n = family.n_functions
    q = len(nodes)
    t0 = time.perf_counter()
    f_matrix, n_eval = build_sample_matrix(family, nodes)
    integrals = [0.0] * n
    for j in range(q):
        wj = weights[j]
        row = f_matrix[j]
        for i in range(n):
            integrals[i] += wj * row[i]
    elapsed = time.perf_counter() - t0
    return integrals, IntegrationStats(n_eval, elapsed, "batched_matvec", n, q)
