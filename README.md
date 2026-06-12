# lowrank-quadrature

**A reduced-basis quadrature engine for integrating large correlated families of functions at once.**

Zero third-party dependencies: the Gauss–Hermite rule (via Golub–Welsch), the SVD (via one-sided Jacobi), and the reduced-basis pipeline are written from scratch — no SciPy optimizers, no LAPACK, no `numpy.linalg.svd` in the core path. This document states the problem precisely, derives the transformation, proves the error bound that controls it, and is explicit about the regime where the speedup is real.

---

## 0. Scope and honesty contract

The naive task is: integrate $N$ functions $f_1, \dots, f_N$ against a fixed weight. Doing it independently is $O(NQ)$ integrand evaluations for a $Q$-node rule. This project exploits **correlation between the functions**, and is explicit about when that helps:

1. We do **not** claim a fixed "75% faster." The speedup is a *derived, measured* quantity equal to roughly $Q/r$ (or $N/r$ in the batched-algebra regime), where $r$ is the **numerical rank** of the family — and we plot it as a function of the requested accuracy (§5).
2. The transformation is exact low-rank projection; the truncation error is **provably** controlled by a single singular value $\sigma_{r+1}$ (Theorem 2). We report that bound and verify it empirically.
3. This is the **Empirical Interpolation Method / reduced-order-modeling** idea applied to quadrature. We name the real literature; the technique is not novel terminology, it is correctly-applied known mathematics.
4. We are explicit about the **curse of dimensionality**: tensor-product Gauss–Hermite is $Q^d$ nodes; for high $d$ we switch to Smolyak sparse grids or quasi–Monte Carlo and report the honest scaling (§6).

---

## 1. Problem statement

Given a parameterized family $f(\cdot\,; \theta) : \Omega \to \mathbb{R}$ sampled at parameters $\theta_1, \dots, \theta_N$, a weight $w \ge 0$ on $\Omega$, compute the vector of integrals

$$
I_i \;=\; \int_{\Omega} f(x;\theta_i)\, w(x)\, dx, \qquad i = 1, \dots, N .
$$

The motivating case: $f(x;\theta_i)$ is an expensive payoff/pricing kernel evaluated under Gaussian shocks $x$, and the $\theta_i$ index thousands of correlated scenarios. Evaluating one integrand at one node costs $\kappa$ (large); the naive cost is $\kappa N Q$.

---

## 2. Quadrature background (built from scratch)

A quadrature rule is nodes/weights $\{(x_j, \omega_j)\}_{j=1}^{Q}$ with $\int_\Omega g(x) w(x)\,dx \approx \sum_{j} \omega_j\, g(x_j)$. For the Gaussian weight $w(x) = e^{-x^2}$ on $\mathbb{R}$ we use **Gauss–Hermite**.

### Theorem 0 (Gauss–Hermite exactness and error). The $Q$-point Gauss–Hermite rule is exact for all polynomials of degree $\le 2Q-1$, and for smooth $f$,

$$
\int_{-\infty}^{\infty} e^{-x^2} f(x)\,dx \;-\; \sum_{j=1}^{Q}\omega_j f(x_j)
\;=\; \frac{Q!\,\sqrt{\pi}}{2^{Q}\,(2Q)!}\, f^{(2Q)}(\xi), \qquad \xi \in \mathbb{R}.
$$

The nodes $x_j$ are the roots of the degree-$Q$ Hermite polynomial; we compute them from scratch as the **eigenvalues of the symmetric tridiagonal Jacobi matrix** of the Hermite three-term recurrence (Golub–Welsch), with weights from the squared first components of the orthonormal eigenvectors. No special-function library is used.

---

## 3. The transformation

Form the **sample matrix** $F \in \mathbb{R}^{Q \times N}$ with $F_{ji} = f(x_j; \theta_i)$, and let $\boldsymbol{\omega} \in \mathbb{R}^{Q}$ be the weight vector. Then the entire integral vector is one matrix-vector product:

$$
I = F^{\top} \boldsymbol{\omega}, \qquad I_i = \sum_{j=1}^{Q} \omega_j F_{ji}.
$$

That alone is just batching ($O(QN)$). The leverage comes from correlation: if the family is (numerically) **low rank**, the thin SVD $F = U\Sigma V^{\top}$ truncated to rank $r$ gives $F_r = U_r \Sigma_r V_r^{\top}$ with $U_r \in \mathbb{R}^{Q\times r}$, and

$$
I \approx F_r^{\top}\boldsymbol{\omega}
= V_r\,\Sigma_r\,\big(U_r^{\top}\boldsymbol{\omega}\big)
= V_r\,\underbrace{\big(\Sigma_r (U_r^{\top}\boldsymbol{\omega})\big)}_{\text{compute }r\text{ shared integrals once}} .
$$

Read operationally: $U_r$ are $r$ **shared basis functions** sampled at the nodes; $U_r^\top \boldsymbol\omega$ integrates each basis function **exactly once** (the expensive shared kernel); $V_r$ holds each function's coordinates in that basis. The per-function work collapses from $Q$ to $r$.

### Where the speedup is real — two honest regimes

- **Evaluation-bound (the important one).** When $\kappa$ dominates, we avoid sampling all $N$ functions at all $Q$ nodes. Using the **Empirical Interpolation Method** (Barrault et al. 2004) we select $r$ "magic" interpolation points; each new function needs only $r$ evaluations (at those points) to recover its coordinates, while the $r$ basis integrals are precomputed once with the full rule. Cost drops from $\kappa NQ$ to $\approx \kappa(rQ + Nr)$, a **speedup $\approx Q/r$** once $N \gg Q$. This is the figure we report — it is large precisely when the family is strongly correlated ($r \ll Q$).
- **Algebra-bound (amortized).** When evaluations are cheap but $N$ is huge and many batches share a basis, the $O(QN)$ factorization amortizes across batches and per-batch cost falls from $O(QN)$ to $O((Q+N)r)$, a **speedup $\approx N/r$** in the dominant term.

We report **which regime** a benchmark is in and the **measured** $r$, never a flat percentage.

---

## 4. Why truncated SVD is the right projection

### Theorem 1 (Eckart–Young–Mirsky). Among all matrices $B$ of rank $\le r$, $F_r = U_r\Sigma_r V_r^\top$ minimizes both $\|F - B\|_F$ and $\|F - B\|_2$, with $\|F - F_r\|_2 = \sigma_{r+1}$ and $\|F - F_r\|_F^2 = \sum_{k>r}\sigma_k^2$.

**Proof (spectral norm).** Let $B$ have $\operatorname{rank}(B) \le r$, so $\dim\ker(B) \ge N - r$. Let $W = \operatorname{span}\{v_1, \dots, v_{r+1}\}$ be the span of the top $r+1$ right singular vectors, $\dim W = r+1$. Since $(N-r) + (r+1) = N+1 > N$, the subspaces intersect: pick a unit vector $w \in \ker(B) \cap W$, $w = \sum_{k=1}^{r+1} c_k v_k$ with $\sum_k c_k^2 = 1$. Because $Bw = 0$ and $F v_k = \sigma_k u_k$,

$$
\|(F - B)w\|_2^2 = \|F w\|_2^2 = \Big\|\sum_{k=1}^{r+1} c_k \sigma_k u_k\Big\|_2^2 = \sum_{k=1}^{r+1} c_k^2 \sigma_k^2 \ \ge\ \sigma_{r+1}^2 \sum_k c_k^2 = \sigma_{r+1}^2,
$$

using orthonormality of the $u_k$ and $\sigma_1 \ge \dots \ge \sigma_{r+1}$. Hence $\|F - B\|_2 \ge \sigma_{r+1} = \|F - F_r\|_2$, so $F_r$ is optimal. The Frobenius case follows from the same singular-value majorization. $\blacksquare$

### Theorem 2 (integration error is controlled by one singular value). Let $\hat I = F_r^\top \boldsymbol\omega$ be the rank-$r$ integral estimate. Then

$$
\big\| I - \hat I \big\|_2 \;=\; \big\|(F - F_r)^\top \boldsymbol\omega\big\|_2 \;\le\; \|F - F_r\|_2\,\|\boldsymbol\omega\|_2 \;=\; \sigma_{r+1}\,\|\boldsymbol\omega\|_2 .
$$

**Proof.** $I - \hat I = (F - F_r)^\top \boldsymbol\omega$; apply the operator-norm inequality $\|A^\top x\|_2 \le \|A^\top\|_2 \|x\|_2 = \|A\|_2\|x\|_2$ and Theorem 1. $\blacksquare$

This is the whole control story: **choose $r$ so that $\sigma_{r+1}\|\boldsymbol\omega\|_2$ is below tolerance, and every one of the $N$ integrals inherits that accuracy.** The benchmark verifies the predicted bound against the realized error.

---

## 5. Benchmark protocol

Reproducible from `bench/`:

1. **Spectrum:** plot the singular values $\sigma_k$ of $F$; the decay *is* the available speedup ($r$ = knee).
2. **Error bound (Theorem 2):** overlay measured $\max_i |I_i - \hat I_i|$ against the predicted $\sigma_{r+1}\|\boldsymbol\omega\|_2$ as $r$ grows; the prediction must dominate.
3. **Speedup vs. accuracy:** measured wall-clock and evaluation-count speedup vs. requested tolerance, with the regime (eval-bound vs algebra-bound) labeled, against the sequential baseline.
4. **Exactness:** Gauss–Hermite reproduces moments of the Gaussian to machine precision (Theorem 0).
5. **SVD correctness:** from-scratch one-sided Jacobi SVD checked against analytic singular values on constructed matrices.

### Results

The charts below are the verbatim output of `bench/bench_reduced.py` (deterministic seeds; the wall-clock figures in Figure 5 are from a reference pure-Python run and are illustrative — the evaluation-count results are machine-independent).

#### Figure 1 — Singular-value spectrum decay vs cluster tightness

Family: `exp(a_i x)`, N = 1200 functions, Q = 32 Gauss-Hermite nodes. `a_i` drawn uniformly in `1 +/- spread/2`. Tighter clusters compress to lower numerical rank.

| spread | s1/s0 | s2/s0 | s4/s0 | s6/s0 | s8/s0 | s10/s0 | rank@1e-10 |
|---|---|---|---|---|---|---|---|
| 0.5 | 3.1e-02 | 1.9e-03 | 7.2e-06 | 2.4e-08 | 7.0e-11 | 1.4e-13 | 8 |
| 0.25 | 2.7e-02 | 8.7e-04 | 8.0e-07 | 6.6e-10 | 4.7e-13 | 2.3e-16 | 7 |
| 0.125 | 1.7e-02 | 2.6e-04 | 6.0e-08 | 1.2e-11 | 2.2e-15 | 2.8e-17 | 6 |
| 0.0625 | 9.1e-03 | 7.0e-05 | 4.0e-09 | 2.0e-13 | 5.7e-17 | 1.5e-17 | 5 |

```text
sigma_k / sigma_0   (spread = 0.25, log axis: full bar = 1, empty = 1e-16)
 s0 | ################################## 1.0e+00
 s1 | ###############################... 2.7e-02
 s2 | ###########################....... 8.7e-04
 s3 | ########################.......... 2.7e-05
 s4 | #####################............. 8.0e-07
 s5 | ##################................ 2.4e-08
 s6 | ##############.................... 6.6e-10
 s7 | ###########....................... 1.8e-11
 s8 | ########.......................... 4.7e-13
 s9 | ####.............................. 1.1e-14
s10 | #................................. 2.3e-16
s11 | .................................. 3.1e-17
```

#### Figure 2 — Empirical error vs the Theorem 2 bound

N = 2000, Q = 32, spread = 0.25. Bound: `||I - I_hat||_2 <= sigma_(r+1) ||w||_2`. `I = F^T w` (exact) is the M2 baseline; the EIM error is measured against it. The bound holds at **every** rank.

| r | sigma_(r+1) | bound | \|\|I-I_hat\|\|_2 (proj) | EIM max-rel | <=bound? |
|---|---|---|---|---|---|
| 1 | 2.24e+03 | 1.57e+03 | 4.12e+01 | 7.08e-01 | ok |
| 2 | 7.18e+01 | 5.02e+01 | 7.40e+00 | 1.83e-01 | ok |
| 3 | 2.22e+00 | 1.55e+00 | 6.47e-01 | 2.75e-02 | ok |
| 4 | 6.64e-02 | 4.64e-02 | 2.76e-02 | 1.10e-03 | ok |
| 5 | 1.95e-03 | 1.36e-03 | 3.31e-04 | 8.52e-05 | ok |
| 6 | 5.50e-05 | 3.85e-05 | 1.27e-05 | 1.46e-07 | ok |
| 7 | 1.53e-06 | 1.07e-06 | 2.26e-07 | 8.84e-09 | ok |
| 8 | 3.91e-08 | 2.74e-08 | 7.74e-09 | 2.04e-10 | ok |
| 9 | 9.04e-10 | 6.32e-10 | 7.06e-11 | 1.42e-11 | ok |
| 10 | 1.88e-11 | 1.32e-11 | 3.38e-12 | 2.32e-14 | ok |
| 11 | 2.66e-12 | 1.86e-12 | 2.99e-13 | 9.57e-15 | ok |
| 12 | 1.23e-12 | 8.58e-13 | 2.44e-13 | 1.30e-15 | ok |

```text
correct digits of the SVD-projection integral  (full bar = 16 digits)
 r=1 | ..................................
 r=2 | ..................................
 r=3 | ..................................
 r=4 | ###...............................
 r=5 | #######...........................
 r=6 | ##########........................
 r=7 | ##############....................
 r=8 | #################.................
 r=9 | ######################............
r=10 | ########################..........
r=11 | ###########################.......
r=12 | ###########################.......
```

#### Figure 3 — Evaluation speedup vs target accuracy

N = 2000, Q = 32, spread = 0.25. Rank r is the smallest with `sigma_(r+1) ||w|| <= target * ||I||`. Naive cost = N·Q evaluations.

| target | rank r | Q/r | naive evals | reduced evals | eval speedup | EIM rel err |
|---|---|---|---|---|---|---|
| 1e-02 | 4 | 8.0 | 64000 | 2080+8000=10080 | 6.35x | 1.1e-03 |
| 1e-04 | 5 | 6.4 | 64000 | 2080+10000=12080 | 5.30x | 8.5e-05 |
| 1e-06 | 6 | 5.3 | 64000 | 2080+12000=14080 | 4.55x | 1.5e-07 |
| 1e-08 | 8 | 4.0 | 64000 | 2080+16000=18080 | 3.54x | 2.0e-10 |
| 1e-10 | 9 | 3.6 | 64000 | 2080+18000=20080 | 3.19x | 1.4e-11 |

```text
total evaluation speedup vs naive (incl. setup)  by target accuracy
1e-02 | ################################## 6.35x
1e-04 | ############################...... 5.30x
1e-06 | ########################.......... 4.55x
1e-08 | ###################............... 3.54x
1e-10 | #################................. 3.19x
```

#### Figure 4 — Speedup scaling with node count Q

N = 1000, spread = 0.25, target rel accuracy = 1e-08. The intrinsic rank r grows slowly with Q, so the Q/r speedup increases — the lever that makes the method pay off more as the rule gets finer.

| Q | rank r | Q/r | naive evals | reduced evals | eval speedup | EIM rel err |
|---|---|---|---|---|---|---|
| 16 | 7 | 2.3 | 16000 | 8072 | 1.98x | 7.5e-10 |
| 24 | 7 | 3.4 | 24000 | 8608 | 2.79x | 1.3e-08 |
| 32 | 8 | 4.0 | 32000 | 10144 | 3.15x | 2.1e-10 |
| 48 | 8 | 6.0 | 48000 | 11216 | 4.28x | 4.3e-09 |
| 64 | 9 | 7.1 | 64000 | 13288 | 4.82x | 9.7e-10 |

```text
evaluation speedup vs naive  by node count Q
Q=16 | ##############.................... 1.98x
Q=24 | ####################.............. 2.79x
Q=32 | ######################............ 3.15x
Q=48 | ##############################.... 4.28x
Q=64 | ################################## 4.82x
```

#### Figure 5 — Runtime regime: when the eval-count speedup is realised in wall-clock

N = 800, Q = 32, spread = 0.25. The reduced model is built **once** and reused across the stream, so the steady-state metric is the online cost (r evaluations + O(r²) recombination per function). Online wall-clock speedup approaches the eval-count limit Q/r as the per-evaluation kernel cost grows — the evaluation-bound regime of §3.

| per-eval work | naive (ms) | reduced online (ms) | online runtime speedup | Q/r limit |
|---|---|---|---|---|
| 0 | 10.2 | 5.5 | 1.84x | 4.00x |
| 25 | 79.5 | 23.2 | 3.43x | 4.00x |
| 100 | 275.6 | 72.9 | 3.78x | 4.00x |
| 400 | 1131.3 | 288.1 | 3.93x | 4.00x |

_One-time setup: 342 ms over 2144 evaluations, amortised to ~0 across the stream. Eval-count speedup: 4.00x online (= Q/r, r = 8), 3.00x including setup. Online wall-clock speedup climbs toward the Q/r limit as the kernel cost dominates the O(r²) recombination overhead. For a cheap integrand the recombination overhead caps the realisable wall-clock gain; the method targets the expensive-kernel regime._

---

## 6. High dimension (curse-of-dimensionality honesty)

Tensor-product Gauss–Hermite uses $Q^d$ nodes — intractable for large $d$. Two honest escapes, both implemented from scratch:

- **Smolyak sparse grids:** $O\!\big(Q\,(\log Q)^{d-1}\big)$ nodes for comparable accuracy on functions with bounded mixed derivatives.
- **Quasi–Monte Carlo (Sobol):** integration error $O\!\big(N^{-1}(\log N)^d\big)$ versus plain Monte Carlo's $O(N^{-1/2})$, when the integrand has bounded variation in the Hardy–Krause sense.

The low-rank transformation of §3–4 is **orthogonal** to the node choice — it composes with any of these rules, since it only ever sees the sample matrix $F$.

### Results

Verbatim output of `bench/bench_highdim.py` (deterministic; node counts and errors are machine-independent).

**Node-count scaling — Smolyak vs. the $m^d$ tensor grid** (sparse level 3, so $m=9$ per axis):

| d | sparse nodes | tensor $m^d$ | tensor / sparse |
|--:|-------------:|-----------:|----------------:|
| 2 | 29 | 81 | 3× |
| 4 | 137 | 6,561 | 48× |
| 6 | 389 | 531,441 | 1,366× |
| 8 | 849 | 43,046,721 | 50,703× |
| 10 | 1,581 | 3,486,784,401 | **2,205,430×** |

The sparse grid grows ~polynomially ($10^{3.2}$ nodes at d=10) while the tensor grid explodes exponentially ($10^{9.5}$) — the curse of dimensionality, sidestepped.

**Smolyak accuracy vs. level** (`exp(∑xₖ)` over $[-1,1]^6$ — error falls geometrically, nodes stay polynomial):

| level | nodes | rel. error |
|------:|------:|-----------:|
| 1 | 13 | 2.1e-01 |
| 3 | 389 | 1.8e-03 |
| 5 | 4,865 | 1.9e-05 |
| 6 | 15,121 | 1.3e-06 |

**QMC vs. Monte-Carlo** (`exp(∑xₖ)` over $[0,1]^8$, RMS relative error over 8 randomizations):

| N | QMC RMS err | MC RMS err |
|--:|------------:|-----------:|
| 256 | 9.3e-03 | 3.6e-02 |
| 1024 | 2.0e-03 | 2.1e-02 |
| 4096 | 6.7e-04 | 1.1e-02 |
| 16384 | **7.3e-05** | 7.8e-03 |

Empirical convergence: **QMC error ~ $N^{-1.16}$, MC error ~ $N^{-0.37}$** — matching theory ($N^{-1}$ up to logs for QMC, $N^{-1/2}$ for MC). The Joe–Kuo direction numbers are validated by the $(0,m,2)$-net property (`tests/test_qmc.py`); a wrong table would collapse QMC to the MC rate.

---

## 7. Repository layout

```
lowrank-quadrature/
  README.md                 <- this document
  src/
    hermite.py               Golub-Welsch Gauss-Hermite from scratch
    svd.py                   one-sided Jacobi SVD from scratch
    families.py              parameterized function families (+ analytic integrals)
    sample_matrix.py         build F; audited evaluation counter
    baseline.py              naive sequential + batched-matvec integrators
    reduced.py               truncated-SVD projection + EIM magic points
    sparse_grid.py           Smolyak sparse grid (Clenshaw-Curtis)
    qmc.py                   Sobol sequence + inverse-normal QMC
  tests/
    test_hermite.py          exactness up to degree 2Q-1 (Theorem 0)
    test_baseline.py         end-to-end batched integration
    test_svd.py              vs analytic & NumPy singular values
    test_reduced.py          Theorem 2 bound + EIM speedup
    test_sparse_grid.py      Smolyak total-degree exactness + node scaling
    test_qmc.py              Sobol (0,m,2)-net + QMC-vs-MC convergence
  bench/
    bench_baseline.py        O(NQ) baseline profile
    bench_reduced.py         spectrum, Theorem 2, speedup charts (sec. 5)
    bench_highdim.py         Smolyak + QMC curse-of-dimensionality charts (sec. 6)
```

## 8. Roadmap / milestones

- **M0** — this README + proofs (done).
- **M1** — Golub–Welsch Gauss–Hermite; exactness tests (Theorem 0). **(done — `src/hermite.py`, `tests/test_hermite.py`)**
- **M2** — sample-matrix builder + naive sequential baseline. **(done — `src/{families,sample_matrix,baseline}.py`, `tests/test_baseline.py`, `bench/bench_baseline.py`)**
- **M3** — from-scratch one-sided Jacobi SVD; correctness tests. **(done — `src/svd.py`, `tests/test_svd.py`)**
- **M4** — reduced-basis projection + EIM magic points. **(done — `src/reduced.py`, `tests/test_reduced.py`)**
- **M5** — error-vs-rank and speedup-vs-accuracy benchmarks; **verify Theorem 2** empirically. **(done — `bench/bench_reduced.py`)**
- **M6** — Smolyak sparse grids + Sobol QMC; curse-of-dimensionality charts. **(done — `src/{sparse_grid,qmc}.py`, `tests/test_{sparse_grid,qmc}.py`, `bench/bench_highdim.py`: Clenshaw–Curtis Smolyak with total-degree exactness $2L+1$ and $2.2\times10^6$ node reduction at d=10; Sobol with verified $(0,m,2)$-net property and $N^{-1.16}$ QMC convergence; results in §6.)**
- **M7** — polish, prose pass, profiling appendix.

## 9. References

- C. Eckart, G. Young, *The approximation of one matrix by another of lower rank*, Psychometrika, 1936.
- L. Mirsky, *Symmetric gauge functions and unitarily invariant norms*, Quart. J. Math., 1960.
- G. H. Golub, J. H. Welsch, *Calculation of Gauss quadrature rules*, Math. Comp., 1969.
- M. Barrault, Y. Maday, N. C. Nguyen, A. T. Patera, *An 'empirical interpolation' method*, C. R. Acad. Sci. Paris, 2004.
- S. A. Smolyak, *Quadrature and interpolation formulas for tensor products of certain classes of functions*, 1963.
- H. Niederreiter, *Random Number Generation and Quasi-Monte Carlo Methods*, SIAM, 1992.
- G. H. Golub, C. F. Van Loan, *Matrix Computations*, 4th ed. (one-sided Jacobi SVD, §8.5).
