"""
M5 benchmark harness for the reduced-basis quadrature engine.
============================================================

Emits Markdown (tables + ASCII bar charts in fenced code blocks) ready to paste
into the README's Benchmarks section.  Zero third-party dependencies.

It sweeps the three axes the README cares about and tracks:

  1. Singular-value spectrum decay vs cluster tightness.
  2. Empirical error vs the Theorem 2 bound  ||I - I_hat||_2 <= sigma_{r+1} ||w||_2.
  3. Evaluation- and runtime-speedup vs target accuracy, against the M2 baseline,
     including how the speedup scales with the node count Q, and the regime in
     which the eval-count speedup is actually realised in wall-clock.

    python bench/bench_reduced.py
"""

from __future__ import annotations

import math
import os
import random
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from hermite import gauss_hermite  # noqa: E402
from families import FunctionFamily, ExponentialFamily  # noqa: E402
from sample_matrix import build_sample_matrix  # noqa: E402
from baseline import naive_sequential  # noqa: E402
from svd import svd  # noqa: E402
from reduced import build_reduced_model, integrate_family_eim  # noqa: E402


# ----------------------------------------------------------------------------- #
#  Text/ASCII formatting helpers (plain-markdown friendly)                       #
# ----------------------------------------------------------------------------- #
def md_table(headers, rows) -> str:
    out = ["| " + " | ".join(headers) + " |",
           "|" + "|".join("---" for _ in headers) + "|"]
    for row in rows:
        out.append("| " + " | ".join(str(c) for c in row) + " |")
    return "\n".join(out)


def bar(frac: float, width: int = 34, fill: str = "#") -> str:
    frac = 0.0 if frac < 0 else (1.0 if frac > 1 else frac)
    n = int(round(frac * width))
    return fill * n + "." * (width - n)


def ascii_chart(title: str, labels, fracs, annots, width: int = 34) -> str:
    lines = ["```text", title]
    lw = max(len(str(l)) for l in labels)
    for lab, fr, an in zip(labels, fracs, annots):
        lines.append(f"{str(lab):>{lw}} | {bar(fr, width)} {an}")
    lines.append("```")
    return "\n".join(lines)


def time_best(fn, repeats: int = 3):
    best = math.inf
    result = None
    for _ in range(repeats):
        t0 = time.perf_counter()
        result = fn()
        dt = time.perf_counter() - t0
        best = min(best, dt)
    return result, best


# ----------------------------------------------------------------------------- #
#  A family wrapper that simulates an expensive per-evaluation kernel.           #
#  The extra work does NOT change the returned value, so analytic integrals      #
#  remain valid; it only models the per-evaluation cost kappa.                   #
# ----------------------------------------------------------------------------- #
class CostlyFamily(FunctionFamily):
    name = "costly"

    def __init__(self, base: FunctionFamily, work: int):
        self.base = base
        self.work = work

    @property
    def n_functions(self) -> int:
        return self.base.n_functions

    def evaluate(self, i: int, x: float) -> float:
        acc = 0.0
        for k in range(self.work):
            acc += math.sin(x + k)
        return self.base.evaluate(i, x) + 0.0 * acc

    def exact_integral(self, i: int):
        return self.base.exact_integral(i)


def make_family(n_funcs: int, spread: float, seed: int = 4242) -> ExponentialFamily:
    rng = random.Random(seed)
    return ExponentialFamily([1.0 + spread * (rng.random() - 0.5) for _ in range(n_funcs)])


def build_dataset(n_funcs: int, q: int, spread: float):
    nodes, weights = gauss_hermite(q)
    fam = make_family(n_funcs, spread)
    f_matrix, _ = build_sample_matrix(fam, nodes)
    u_mat, s_vals, v_mat = svd(f_matrix)
    exact = [fam.exact_integral(i) for i in range(n_funcs)]
    w_norm = math.sqrt(sum(w * w for w in weights))
    i_norm = math.sqrt(sum(v * v for v in exact))
    return dict(fam=fam, nodes=nodes, weights=weights, F=f_matrix,
                U=u_mat, S=s_vals, V=v_mat, exact=exact, w_norm=w_norm, i_norm=i_norm)


def svd_project(ds, r):
    U, S, V, w = ds["U"], ds["S"], ds["V"], ds["weights"]
    q, n = len(w), len(V)
    r = min(r, len(S))
    t = [sum(U[j][k] * w[j] for j in range(q)) for k in range(r)]
    st = [S[k] * t[k] for k in range(r)]
    return [sum(V[i][k] * st[k] for k in range(r)) for i in range(n)]


def rank_for_rel_accuracy(S, w_norm, i_norm, target_rel) -> int:
    tol_abs = target_rel * i_norm
    for r in range(1, len(S)):
        if S[r] * w_norm <= tol_abs:
            return r
    return len(S)


def train_indices(n_funcs: int, count: int = 64):
    step = max(1, n_funcs // count)
    return list(range(0, n_funcs, step))


def two_norm_diff(a, b) -> float:
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def max_rel(a, b) -> float:
    return max(abs(x - y) / abs(y) for x, y in zip(a, b) if y != 0.0)


# ----------------------------------------------------------------------------- #
#  Section 1 -- spectrum decay vs cluster tightness                              #
# ----------------------------------------------------------------------------- #
def section_spectrum(n_funcs=1200, q=32):
    print("### 1. Singular-value spectrum decay vs cluster tightness\n")
    print(f"Family: `exp(a_i x)`, N = {n_funcs} functions, Q = {q} Gauss-Hermite nodes. "
          f"`a_i` drawn uniformly in `1 +/- spread/2`.\n")
    spreads = [0.5, 0.25, 0.125, 0.0625]
    ks = [1, 2, 4, 6, 8, 10]
    rows = []
    datasets = {}
    for sp in spreads:
        ds = build_dataset(n_funcs, q, sp)
        datasets[sp] = ds
        S = ds["S"]
        s0 = S[0]
        ratios = [f"{S[k] / s0:.1e}" for k in ks]
        rank = sum(1 for s in S if s > 1e-10 * s0)
        rows.append([sp] + ratios + [rank])
    print(md_table(["spread"] + [f"s{k}/s0" for k in ks] + ["rank@1e-10"], rows))
    print()
    # ASCII decay for the representative spread 0.25
    ds = datasets[0.25]
    S = ds["S"]
    s0 = S[0]
    decades = 16.0
    labels = [f"s{k}" for k in range(12)]
    fracs = [max(0.0, decades + math.log10(S[k] / s0)) / decades for k in range(12)]
    annots = [f"{S[k] / s0:.1e}" for k in range(12)]
    print(ascii_chart("sigma_k / sigma_0   (spread = 0.25, log axis: full bar = 1, empty = 1e-16)",
                      labels, fracs, annots))
    print()
    return datasets


# ----------------------------------------------------------------------------- #
#  Section 2 -- empirical error vs Theorem 2 bound                               #
# ----------------------------------------------------------------------------- #
def section_error_vs_bound(ds):
    print("### 2. Empirical error vs the Theorem 2 bound\n")
    n = len(ds["V"])
    q = len(ds["weights"])
    print(f"N = {n}, Q = {q}, spread = 0.25.  Bound: "
          f"`||I - I_hat||_2 <= sigma_(r+1) ||w||_2`.  "
          f"`I = F^T w` (exact) computed by the M2 baseline; EIM error is vs that baseline.\n")
    exact, _ = naive_sequential(ds["fam"], ds["nodes"], ds["weights"])
    S, w_norm = ds["S"], ds["w_norm"]
    tr = train_indices(n)
    rows = []
    digit_labels, digit_bound, digit_meas = [], [], []
    for r in range(1, 13):
        proj = svd_project(ds, r)
        proj_err = two_norm_diff(proj, exact)
        bound = S[r] * w_norm if r < len(S) else 0.0
        model, _ = build_reduced_model(ds["fam"], ds["nodes"], ds["weights"], tr, rank=r)
        eim_vals, _ = integrate_family_eim(ds["fam"], model)
        eim_err = max_rel(eim_vals, exact)
        ok = "ok" if proj_err <= bound * (1 + 1e-9) + 1e-12 else "FAIL"
        rows.append([r, f"{S[r]:.2e}" if r < len(S) else "-",
                     f"{bound:.2e}", f"{proj_err:.2e}", f"{eim_err:.2e}", ok])
        digit_labels.append(f"r={r}")
        digit_bound.append(min(1.0, (-math.log10(bound) if bound > 0 else 16) / 16.0))
        digit_meas.append(min(1.0, (-math.log10(proj_err) if proj_err > 0 else 16) / 16.0))
    print(md_table(["r", "sigma_(r+1)", "bound", "||I-I_hat||_2 (proj)", "EIM max-rel", "<=bound?"], rows))
    print()
    print(ascii_chart("correct digits of the SVD-projection integral  (full bar = 16 digits)",
                      digit_labels, digit_meas, [""] * len(digit_labels)))
    print()


# ----------------------------------------------------------------------------- #
#  Section 3 -- speedup vs target accuracy                                       #
# ----------------------------------------------------------------------------- #
def section_speedup_vs_accuracy(ds):
    print("### 3. Evaluation speedup vs target accuracy\n")
    n = len(ds["V"])
    q = len(ds["weights"])
    print(f"N = {n}, Q = {q}, spread = 0.25.  Rank r chosen as the smallest with "
          f"`sigma_(r+1) ||w|| <= target * ||I||`.  Naive cost = N*Q evaluations.\n")
    exact, _ = naive_sequential(ds["fam"], ds["nodes"], ds["weights"])
    naive_eval = n * q
    tr = train_indices(n)
    targets = [1e-2, 1e-4, 1e-6, 1e-8, 1e-10]
    rows = []
    sp_labels, sp_fracs, sp_annots = [], [], []
    speedups = []
    for tgt in targets:
        r = rank_for_rel_accuracy(ds["S"], ds["w_norm"], ds["i_norm"], tgt)
        model, setup_eval = build_reduced_model(ds["fam"], ds["nodes"], ds["weights"], tr, rank=r)
        eim_vals, online_eval = integrate_family_eim(ds["fam"], model)
        red_eval = setup_eval + online_eval
        eim_err = max_rel(eim_vals, exact)
        speed = naive_eval / red_eval
        speedups.append(speed)
        rows.append([f"{tgt:.0e}", r, f"{q / r:.1f}", naive_eval,
                     f"{setup_eval}+{online_eval}={red_eval}", f"{speed:.2f}x", f"{eim_err:.1e}"])
        sp_labels.append(f"{tgt:.0e}")
    print(md_table(["target", "rank r", "Q/r", "naive evals", "reduced evals", "eval speedup", "EIM rel err"], rows))
    print()
    smax = max(speedups)
    for tgt, sp in zip(targets, speedups):
        sp_fracs.append(sp / smax)
        sp_annots.append(f"{sp:.2f}x")
    print(ascii_chart("total evaluation speedup vs naive (incl. setup)  by target accuracy",
                      sp_labels, sp_fracs, sp_annots))
    print()


# ----------------------------------------------------------------------------- #
#  Section 4 -- speedup scaling with node count Q                                #
# ----------------------------------------------------------------------------- #
def section_scaling_with_q(n_funcs=1000, spread=0.25, target=1e-8):
    print("### 4. Speedup scaling with node count Q\n")
    print(f"N = {n_funcs}, spread = {spread}, target rel accuracy = {target:.0e}.  "
          f"The intrinsic rank r grows slowly with Q, so the Q/r speedup increases.\n")
    rows = []
    q_labels, q_fracs, q_annots = [], [], []
    speeds = []
    for q in [16, 24, 32, 48, 64]:
        ds = build_dataset(n_funcs, q, spread)
        exact = ds["exact"]
        r = rank_for_rel_accuracy(ds["S"], ds["w_norm"], ds["i_norm"], target)
        tr = train_indices(n_funcs)
        model, setup_eval = build_reduced_model(ds["fam"], ds["nodes"], ds["weights"], tr, rank=r)
        eim_vals, online_eval = integrate_family_eim(ds["fam"], model)
        red_eval = setup_eval + online_eval
        naive_eval = n_funcs * q
        eim_err = max_rel(eim_vals, exact)
        speed = naive_eval / red_eval
        speeds.append(speed)
        rows.append([q, r, f"{q / r:.1f}", naive_eval, red_eval, f"{speed:.2f}x", f"{eim_err:.1e}"])
        q_labels.append(f"Q={q}")
    print(md_table(["Q", "rank r", "Q/r", "naive evals", "reduced evals", "eval speedup", "EIM rel err"], rows))
    print()
    smax = max(speeds)
    for q, sp in zip([16, 24, 32, 48, 64], speeds):
        q_fracs.append(sp / smax)
        q_annots.append(f"{sp:.2f}x")
    print(ascii_chart("evaluation speedup vs naive  by node count Q", q_labels, q_fracs, q_annots))
    print()


# ----------------------------------------------------------------------------- #
#  Section 5 -- when is the eval speedup realised in wall-clock?                 #
# ----------------------------------------------------------------------------- #
def section_runtime_regime(n_funcs=800, q=32, spread=0.25, target=1e-8):
    print("### 5. Runtime regime: when the eval-count speedup is realised in wall-clock\n")
    print(f"N = {n_funcs}, Q = {q}, spread = {spread}.  The reduced model is built ONCE and "
          f"reused across the whole stream, so the steady-state metric is the ONLINE cost: "
          f"r evaluations + O(r^2) recombination per function.  Online wall-clock speedup "
          f"approaches the eval-count limit Q/r as the per-evaluation kernel cost grows "
          f"(the evaluation-bound regime of README section 3).\n")
    ds = build_dataset(n_funcs, q, spread)
    r = rank_for_rel_accuracy(ds["S"], ds["w_norm"], ds["i_norm"], target)
    tr = train_indices(n_funcs)
    nodes, weights = ds["nodes"], ds["weights"]

    # One-time setup (work-independent: magic points depend only on the math function).
    (model, setup_eval), setup_t = time_best(
        lambda: build_reduced_model(ds["fam"], nodes, weights, tr, rank=r), repeats=2)
    naive_eval = n_funcs * q
    online_eval = r * n_funcs
    online_eval_speedup = naive_eval / online_eval          # = Q/r limit
    total_eval_speedup = naive_eval / (setup_eval + online_eval)

    rows = []
    for work in [0, 25, 100, 400]:
        fam = CostlyFamily(make_family(n_funcs, spread), work)
        (_iv, _st), naive_t = time_best(lambda f=fam: naive_sequential(f, nodes, weights), repeats=2)
        _rv, online_t = time_best(lambda f=fam: integrate_family_eim(f, model), repeats=2)
        speed = naive_t / online_t if online_t > 0 else math.inf
        rows.append([work, f"{naive_t * 1e3:.1f}", f"{online_t * 1e3:.1f}",
                     f"{speed:.2f}x", f"{online_eval_speedup:.2f}x"])
    print(md_table(["per-eval work", "naive (ms)", "reduced online (ms)",
                    "online runtime speedup", "Q/r limit"], rows))
    print()
    print(f"_One-time setup: {setup_t * 1e3:.0f} ms over {setup_eval} evaluations, amortised to "
          f"~0 across the stream.  Eval-count speedup: {online_eval_speedup:.2f}x online "
          f"(= Q/r, r = {r}), {total_eval_speedup:.2f}x including setup.  Online wall-clock "
          f"speedup climbs toward the Q/r limit as the kernel cost dominates the O(r^2) "
          f"recombination overhead._\n")


def main() -> int:
    print("## Benchmarks (generated by `bench/bench_reduced.py`)\n")
    datasets = section_spectrum()
    ds_main = datasets[0.25] if 0.25 in datasets else build_dataset(2000, 32, 0.25)
    # sections 2 and 3 share a larger N=2000 dataset for a cleaner spectrum tail
    ds_big = build_dataset(2000, 32, 0.25)
    section_error_vs_bound(ds_big)
    section_speedup_vs_accuracy(ds_big)
    section_scaling_with_q()
    section_runtime_regime()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
