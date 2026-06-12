"""
Smolyak sparse grids from first principles.
==========================================

A full tensor-product rule over [-1, 1]^d with m points per axis needs m^d nodes
-- the curse of dimensionality. The Smolyak construction combines tensor products
of LOW-order 1D rules whose levels sum to a budget, giving a node count that grows
POLYNOMIALLY in d for a fixed level while retaining the accuracy of a much finer
tensor rule on functions with bounded mixed derivatives.

Smolyak combination formula (dimension d, level L, q = L + d):

    A = sum over multi-indices i (i_k >= 1, L+1 <= |i| <= L+d) of
            (-1)^(q-|i|) * C(d-1, q-|i|) * (U_{i_1} (x) ... (x) U_{i_d})

where U_i is the 1D rule at level i and (x) is the tensor product. Coincident
nodes (the nested Clenshaw-Curtis rules share points across levels) have their
weights summed, which is where the sparsity comes from.

1D engine: Clenshaw-Curtis on [-1, 1] with the nested point counts
    n_1 = 1,   n_i = 2^(i-1) + 1   (i >= 2)   ->   1, 3, 5, 9, 17, ...
so level-i nodes are a subset of level-(i+1) nodes. The CC weights are computed
from the closed-form cosine sum (no FFT, no external library).

Zero dependency beyond the standard-library `math` and `itertools`.
"""

from __future__ import annotations

import itertools
import math

__all__ = ["clenshaw_curtis", "cc_level", "smolyak", "integrate_sparse", "tensor_grid_size"]


def clenshaw_curtis(n: int):
    """n-point Clenshaw-Curtis rule on [-1, 1]: nodes cos(j*pi/(n-1)), weights from
    the closed-form cosine sum. Exact for polynomials up to degree n-1."""
    if n < 1:
        raise ValueError("n must be >= 1")
    if n == 1:
        return [0.0], [2.0]
    big_n = n - 1
    nodes = [math.cos(j * math.pi / big_n) for j in range(n)]
    weights = []
    half = big_n // 2
    for j in range(n):
        cj = 1.0 if (j == 0 or j == big_n) else 2.0
        s = 0.0
        for k in range(1, half + 1):
            bk = 1.0 if (2 * k == big_n) else 2.0
            s += bk / (4.0 * k * k - 1.0) * math.cos(2.0 * k * j * math.pi / big_n)
        weights.append(cj / big_n * (1.0 - s))
    return nodes, weights


_cc_cache: dict[int, tuple[list[float], list[float]]] = {}


def cc_level(i: int):
    """Nested Clenshaw-Curtis rule at level i (1-indexed): n_1=1, n_i=2^(i-1)+1."""
    cached = _cc_cache.get(i)
    if cached is not None:
        return cached
    n = 1 if i == 1 else (1 << (i - 1)) + 1
    rule = clenshaw_curtis(n)
    _cc_cache[i] = rule
    return rule


def _compositions(d: int, max_sum: int):
    """All integer tuples of length d with entries >= 1 and sum <= max_sum."""
    if d == 0:
        yield ()
        return
    for first in range(1, max_sum - (d - 1) + 1):
        for rest in _compositions(d - 1, max_sum - first):
            yield (first,) + rest


def smolyak(d: int, level: int, round_digits: int = 10):
    """Smolyak sparse grid over [-1, 1]^d at the given level.

    Returns (nodes, weights) with nodes a list of d-tuples and weights a list of
    floats. Coincident nodes from nested rules are merged (weights summed); node
    keys are rounded to `round_digits` so floating round-off does not split a
    shared point.
    """
    q = level + d
    lo = level + 1
    grid: dict[tuple, float] = {}
    for idx in _compositions(d, q):
        total = sum(idx)
        if total < lo:
            continue
        c = q - total
        coef = ((-1) ** c) * math.comb(d - 1, c)
        if coef == 0:
            continue
        dim_nodes = []
        dim_weights = []
        for ik in idx:
            nodes_1d, weights_1d = cc_level(ik)
            dim_nodes.append(nodes_1d)
            dim_weights.append(weights_1d)
        for combo in itertools.product(*(range(len(nd)) for nd in dim_nodes)):
            key = tuple(round(dim_nodes[k][combo[k]], round_digits) for k in range(d))
            w = float(coef)
            for k in range(d):
                w *= dim_weights[k][combo[k]]
            grid[key] = grid.get(key, 0.0) + w
    nodes = list(grid.keys())
    weights = [grid[k] for k in nodes]
    return nodes, weights


def integrate_sparse(f, nodes, weights) -> float:
    """Apply a sparse-grid rule: sum_j weights[j] * f(nodes[j]), compensated."""
    return math.fsum(weights[j] * f(nodes[j]) for j in range(len(nodes)))


def tensor_grid_size(d: int, level: int) -> int:
    """Node count of the FULL tensor product at the finest 1D resolution Smolyak
    uses at this level (level+1) -- the curse-of-dimensionality baseline m^d."""
    n_fine = 1 if (level + 1) == 1 else (1 << level) + 1
    return n_fine ** d
