"""
M6 benchmark: curse-of-dimensionality artifacts for the README.

Emits Markdown (tables + ASCII charts) for:
  1. Node-count scaling: Smolyak sparse grid vs the m^d tensor grid.
  2. Smolyak accuracy vs level on a smooth high-dimensional integrand.
  3. QMC (Sobol) vs Monte-Carlo convergence in high dimension.

Zero dependency. Deterministic; wall-clock is not reported (counts/errors are
machine-independent).

    python bench/bench_highdim.py
"""

from __future__ import annotations

import math
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from sparse_grid import smolyak, integrate_sparse, tensor_grid_size  # noqa: E402
from qmc import sobol_sequence  # noqa: E402


def bar(frac: float, width: int = 34, fill: str = "#") -> str:
    frac = 0.0 if frac < 0 else (1.0 if frac > 1 else frac)
    n = int(round(frac * width))
    return fill * n + "." * (width - n)


def section_node_scaling():
    print("### 1. Node-count scaling: Smolyak vs. the tensor grid\n")
    level = 3
    print(f"Sparse-grid level {level} (1D rules up to {2 ** level + 1} points). The tensor column "
          f"is the full grid at that resolution, {2 ** level + 1}^d.\n")
    print("| d | sparse nodes | tensor m^d | tensor / sparse |")
    print("|--:|-------------:|-----------:|----------------:|")
    rows = []
    for d in range(1, 11):
        nodes, _ = smolyak(d, level)
        sparse = len(nodes)
        tensor = tensor_grid_size(d, level)
        rows.append((d, sparse, tensor))
        print(f"| {d} | {sparse} | {tensor:,} | {tensor / sparse:,.0f}x |")
    print("\n```text")
    print("log10(node count) vs dimension   (sparse # grows ~polynomially, tensor o exponentially)")
    max_log = math.log10(rows[-1][2])
    for d, sparse, tensor in rows:
        s_bar = bar(math.log10(sparse) / max_log, 28, "#")
        print(f"d={d:2d} | {s_bar} sparse 10^{math.log10(sparse):.1f}   tensor 10^{math.log10(tensor):.1f}")
    print("```\n")


def section_smolyak_accuracy():
    print("### 2. Smolyak accuracy vs. level (smooth integrand, d=6)\n")
    d = 6
    exact = (math.e - 1.0 / math.e) ** d   # integral of exp(sum x_k) over [-1,1]^d

    def f(x):
        return math.exp(math.fsum(x))

    print("Integrand `exp(sum x_k)` over `[-1,1]^6`. Error falls geometrically while the node "
          "count stays polynomial:\n")
    print("| level | nodes | rel. error |")
    print("|------:|------:|-----------:|")
    errs = []
    for level in range(1, 7):
        nodes, weights = smolyak(d, level)
        approx = integrate_sparse(f, nodes, weights)
        err = abs(approx - exact) / exact
        errs.append((level, len(nodes), err))
        print(f"| {level} | {len(nodes)} | {err:.2e} |")
    print("\n```text")
    print("correct digits vs level (full bar = 12 digits)")
    for level, nodes, err in errs:
        digits = -math.log10(err) if err > 0 else 12
        print(f"level {level} | {bar(digits / 12.0)} {digits:.1f} digits ({nodes} nodes)")
    print("```\n")


def _rms_error(samples_errors):
    return math.sqrt(math.fsum(e * e for e in samples_errors) / len(samples_errors))


def section_qmc_vs_mc():
    print("### 3. QMC (Sobol) vs. Monte-Carlo convergence (d=8)\n")
    d = 8
    exact = (math.e - 1.0) ** d            # integral of exp(sum x_k) over [0,1]^d

    def f(p):
        return math.exp(math.fsum(p))

    print("Integrand `exp(sum x_k)` over `[0,1]^8`. RMS relative error over 8 randomizations; "
          "QMC uses scrambled Sobol, MC uses pseudo-random points.\n")
    print("| N | QMC RMS err | MC RMS err | QMC/MC |")
    print("|--:|------------:|-----------:|-------:|")
    rows = []
    for m in (8, 10, 12, 14):
        n = 1 << m
        qmc_errs = []
        mc_errs = []
        for seed in range(8):
            pts = sobol_sequence(d, n, scramble_seed=1000 + seed)
            q = math.fsum(f(p) for p in pts) / n
            qmc_errs.append(abs(q - exact) / exact)
            rng = random.Random(50 + seed)
            mc = math.fsum(f([rng.random() for _ in range(d)]) for _ in range(n)) / n
            mc_errs.append(abs(mc - exact) / exact)
        qr = _rms_error(qmc_errs)
        mr = _rms_error(mc_errs)
        rows.append((n, qr, mr))
        print(f"| {n} | {qr:.2e} | {mr:.2e} | {qr / mr:.2f} |")
    print("\n```text")
    print("RMS relative error vs N (lower bar = smaller error; QMC descends faster)")
    worst = max(max(qr, mr) for _, qr, mr in rows)
    for n, qr, mr in rows:
        print(f"N={n:5d} QMC | {bar(qr / worst)} {qr:.1e}")
        print(f"N={n:5d}  MC | {bar(mr / worst)} {mr:.1e}")
    print("```\n")
    # report empirical convergence rates (slope of log error vs log N)
    def slope(rows_, idx):
        x0, x1 = math.log(rows_[0][0]), math.log(rows_[-1][0])
        y0, y1 = math.log(rows_[0][idx]), math.log(rows_[-1][idx])
        return (y1 - y0) / (x1 - x0)
    print(f"_Empirical convergence: QMC error ~ N^({slope(rows, 1):.2f}), "
          f"MC error ~ N^({slope(rows, 2):.2f}) (theory: QMC ~ N^-1 up to logs, MC ~ N^-0.5)._\n")


def main():
    print("## Benchmarks (generated by `bench/bench_highdim.py`)\n")
    section_node_scaling()
    section_smolyak_accuracy()
    section_qmc_vs_mc()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
