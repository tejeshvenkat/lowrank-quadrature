"""
Profiling harness for the M2 sequential baseline.
=================================================

Measures the cost of integrating a correlated family of N functions with an
n-point Gauss-Hermite rule, for both baseline integrators, as N grows with Q
fixed.  This is the reference curve the reduced-basis engine (M4/M5) will be
plotted against.

The headline metric is EVALUATION COUNT (= N*Q), which is machine independent.
Wall time is reported too, but this baseline is intentionally plain Python, so
read the *scaling* (linear in N), not the absolute constants.

    python bench/bench_baseline.py

Writes bench/results_baseline.csv for the charting step.  Standard library only.
"""

from __future__ import annotations

import csv
import os
import random
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from hermite import gauss_hermite  # noqa: E402
from families import ExponentialFamily  # noqa: E402
from baseline import naive_sequential, batched_matvec  # noqa: E402


def make_correlated_family(n_funcs: int, spread: float = 0.25, seed: int = 12345) -> ExponentialFamily:
    """N exponentials exp(a_i x) with a_i clustered around 1.0.

    The tight cluster makes the sample matrix numerically low rank -- the
    redundancy the reduced-basis method will later exploit.  Here it only sets
    up an honest, representative baseline workload.
    """
    rng = random.Random(seed)
    a = [1.0 + spread * (rng.random() - 0.5) for _ in range(n_funcs)]
    return ExponentialFamily(a)


def best_of(fn, repeats: int):
    """Run fn() `repeats` times; return (result, best_stats) by wall time."""
    best = None
    result = None
    for _ in range(repeats):
        result, stats = fn()
        if best is None or stats.seconds < best.seconds:
            best = stats
    return result, best


def main() -> int:
    q = 32
    nodes, weights = gauss_hermite(q)
    n_values = [64, 128, 256, 512, 1024, 2048, 4096]
    repeats = 3

    rows = []
    header = f"{'N':>6} {'Q':>4} {'method':>16} {'n_eval':>10} {'seconds':>11} {'evals/sec':>13}"
    print(f"Gauss-Hermite baseline profile (Q = {q}, best of {repeats})")
    print(header)
    print("-" * len(header))

    for n in n_values:
        family = make_correlated_family(n)
        for method_name, method in (("naive_sequential", naive_sequential),
                                    ("batched_matvec", batched_matvec)):
            (_integrals, stats) = best_of(lambda m=method, f=family: m(f, nodes, weights), repeats)
            print(f"{n:>6} {q:>4} {method_name:>16} {stats.n_eval:>10} "
                  f"{stats.seconds:>11.6f} {stats.evals_per_sec:>13.3e}")
            rows.append({
                "N": n, "Q": q, "method": method_name,
                "n_eval": stats.n_eval, "seconds": f"{stats.seconds:.8f}",
                "evals_per_sec": f"{stats.evals_per_sec:.6e}",
            })

    out_path = os.path.join(os.path.dirname(__file__), "results_baseline.csv")
    with open(out_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["N", "Q", "method", "n_eval", "seconds", "evals_per_sec"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nWrote {out_path}")

    # Sanity: doubling N should roughly double cost (linear scaling) -- print ratios.
    print("\nNaive wall-time scaling check (should be ~2x per doubling of N):")
    naive_rows = [r for r in rows if r["method"] == "naive_sequential"]
    for prev, cur in zip(naive_rows, naive_rows[1:]):
        ratio = float(cur["seconds"]) / float(prev["seconds"]) if float(prev["seconds"]) > 0 else float("inf")
        print(f"  N {prev['N']:>5} -> {cur['N']:>5}:  time x{ratio:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
