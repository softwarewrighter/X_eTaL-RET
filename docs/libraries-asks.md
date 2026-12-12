# Asks for X_eTaL-libraries

What the RET libraries and tools need from X_eTaL-libraries that it does not have
yet, and bugs they uncovered (docs/plan.md R9). This repository does
not change X_eTaL-libraries: each ask is filed here (and taken to `../X_eTaL-libraries`), the
library uses the workaround noted below or waits, and the workaround
is removed when the ask lands in the known-good commit (`LIBRARIES_COMMIT`, now 1f4cb9d).

Each entry: status (open, filed, landed, dropped), kind (feature, bug,
speed or question), which library or libraries need it, why, a minimal
repro or example, and the workaround in use. Each workaround is also
named on the page of the library that uses it.

| # | Status | Kind | Ask | Libraries | Workaround |
| - | ------ | ---- | --- | --------- | ---------- |
| L1 | open (not landed at 1f4cb9d, 2026-12-11) | feature | Eigenvalues of a general (non-symmetric) real matrix in Matrix: its `e_igenvalues` and `e_igenvectors` are for symmetric matrices only (Jacobi). A predictor's Jacobian is not symmetric, and its eigenvalues (complex pairs included) classify the fixed points of the dynamics it defines. Example: `mx:e_igenvalues 2 2 r_eshape 0.0 -1.0 1.0 0.0` stops ("not symmetric"); wanted: 0 +- 1i | Dynamics | Dynamics' `e_igenvalues`: a reduction to Hessenberg form, then the QR iteration with Francis double shifts, explicit (named on libs/Dynamics/docs/README.md) |
