"""
Sample-matrix construction and the evaluation-cost meter.
========================================================

The sample matrix of a family at a quadrature rule's nodes is

        F in R^{Q x N},   F[j][i] = f_i(x_j),

with rows indexed by the Q nodes and columns by the N functions (the convention
of the README).  Given the weight vector w in R^Q, the entire integral vector is
one transpose-matvec:

        I = F^T w,   I_i = sum_j w[j] * F[j][i].

`build_sample_matrix` materialises F and reports the exact number of integrand
evaluations it cost.

Why count evaluations?
----------------------
In the target application a single f_i(x_j) is an expensive kernel; the naive
cost is N*Q evaluations.  The entire point of the later reduced-basis method is
to need far fewer.  So evaluation count -- not wall-clock, which is machine and
language dependent -- is the invariant we optimise.  `EvalCounter` makes that
count an audited, reported quantity rather than an asserted one.
"""

from __future__ import annotations

__all__ = ["EvalCounter", "build_sample_matrix"]


class EvalCounter:
    """Transparent wrapper that tallies every scalar integrand evaluation."""

    def __init__(self, family):
        self._family = family
        self.count = 0

    @property
    def n_functions(self) -> int:
        return self._family.n_functions

    def evaluate(self, i: int, x: float) -> float:
        self.count += 1
        return self._family.evaluate(i, x)


def build_sample_matrix(family, nodes: list[float]) -> tuple[list[list[float]], int]:
    """Build F (Q x N) with F[j][i] = f_i(nodes[j]); return (F, n_eval)."""
    counter = EvalCounter(family)
    n = family.n_functions
    q = len(nodes)
    f_matrix = [[0.0] * n for _ in range(q)]
    for j in range(q):
        xj = nodes[j]
        row = f_matrix[j]
        for i in range(n):
            row[i] = counter.evaluate(i, xj)
    return f_matrix, counter.count
