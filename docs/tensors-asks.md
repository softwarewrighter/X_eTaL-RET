# Asks for X_eTaL-tensors

What the RET libraries and tools need from X_eTaL-tensors that it does not have
yet, and bugs they uncovered (docs/plan.md R9). This repository does
not change X_eTaL-tensors: each ask is filed here (and taken to `../X_eTaL-tensors`), the
library uses the workaround noted below or waits, and the workaround
is removed when the ask lands in the known-good commit (`TENSORS_COMMIT`, now 61eeeaa).

Each entry: status (open, filed, landed, dropped), kind (feature, bug,
speed or question), which library or libraries need it, why, a minimal
repro or example, and the workaround in use. Each workaround is also
named on the page of the library that uses it.

| # | Status | Kind | Ask | Libraries | Workaround |
| - | ------ | ---- | --- | --------- | ---------- |
| R1 | open (found 2026-12-01, at 711c32f; still open at 61eeeaa, 2026-12-04, and at fb30f10, 2026-12-11: Neural's g_elu is the tanh approximation) | feature | The exact GELU, `x Phi(x) = 0.5 x (1 + erf(x / sqrt 2))` (PyTorch's default `nn.GELU()`, which the RET reference code uses), and its derivative `Phi(x) + x phi(x)`, beside `nn:g_elu`, which is the tanh approximation (PyTorch `approximate='tanh'`). They differ by far more than Tier A's parity tolerance of 1e-9 (plan R6). X_eTaL has `e_rf`, so both are one line. Repro at bcdd353: `nn:g_elu -1.0` is -0.1588080093917233; the exact `-0.5 * 1.0 - e_rf 1.0 / s_qrt 2.0` is -0.15865525393145707 (a difference of 1.5e-4) | Ret | Ret defines `rt:g_eluExact` and `rt:g_eluExactGrad` (its page names this ask); removed when Neural has them |
| R2 | offer (2026-12-01) | feature | Optimization over a flat parameter vector, written for RET and settled: finite differences, SGD, AdamW (PyTorch's, checked against a Python implementation of its formulas), global-norm clipping, warmup and cosine schedules, an EMA momentum warmup (libs/Optim here). Offered to X_eTaL-tensors (or a future X_eTaL-ML) as a library of its own | Optim | none: used from this repository |
| R3 | offer (2026-12-01) | feature | Small dense linear algebra for symmetric matrices: covariance, the top-k eigenpairs by power iteration with deflation, effective rank, Gauss-Jordan solve with partial pivoting, ridge probes (libs/Closure here). Contract has products, not these | Closure, Baselines | none: used from this repository |
