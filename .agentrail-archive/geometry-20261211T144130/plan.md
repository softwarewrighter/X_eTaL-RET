## Saga 6 -- closure and geometry  [ACTIVE: the user chose it, 2026-12-04; reviewed 2026-12-08]

Approximate closure measured properly, and the geometry of the
dynamics a trained predictor defines. The user chose all four parts
(2026-12-08): longer rollouts, the dynamics' geometry (local Jacobians
of the predictor, the vector field `v(z) = F(z) - z`, fixed points,
divergence and recurrence of nearby rollouts), the intrinsic dimension
of the macrostate cloud, and the paper's attention encoder in Tier A
(R4). Each is measured first on the simulated systems, where the
answer is known (the chain is linear, so its Jacobian is its
propagator; the gas's walls are not), then on Pythia-160M: the local
depth-1 and depth-0 checkpoints and the captured traces in work/, only
derived numbers and images published (no predictor in the browser, no
weights, no Pile-derived data; the user, 2026-12-02 and 2026-12-08).
Tier A is the oracle and Tier B the runner, equal in f64 at a size
both can run (R10's hygiene: every setting and reading rule committed
before its first number, no change beside every rollout, negative
results kept). Links to X_eTaL-manifolds, which does not exist yet
(none of its functions are assumed). Host: super for every step.

| Step | Slug | What |
| ---- | ---- | ---- |
| 1 | pins | move XETAL_COMMIT, LIBRARIES_COMMIT and TENSORS_COMMIT to their mains (a `vendor` commit; every library baseline, the demos, the experiments, the Rust workspaces, the site's engine with the runnable demos, and web-smoke re-run; whatever changed, explained); X1 and X2 status recorded |
| 2 | attention-encoder | Ret's depth-1 encoder (the paper's: one causal transformer layer, full-head rotary, before the output map and its LayerNorm) in Tier A, forward and hand-derived backward, against finite differences, causality tested, equal to Tier B's in f64; whether any Tier A finding changes with it on the simulated systems (settings fixed first) |
| 3 | long-rollouts | closure over many steps: R^2 against horizon with no change beside it, the horizon where each representation falls below no change, on the gas, chain and disks (Tier A at a small size, Tier B at the experiments' sizes) and on Pythia's planted and held-out stories with both checkpoints; results.md, experiments.md, the site's charts |
| 4 | vector-field | the predictor's local Jacobian (Tier A by hand, Tier B by autodiff, equal in f64), the field `v(z) = F(z) - z` along trajectories, fixed points found by Newton's method from many starts with their Jacobians' eigenvalues (attracting, repelling, saddle); checked on the chain (linear, known) before the gas, the disks and Pythia; images drawn from the records |
| 5 | divergence | nearby rollouts: the growth of a small perturbation over horizons (a finite-time Lyapunov estimate, beside the Jacobians' product), and recurrence (returns within a distance, by horizon); on the simulated systems and Pythia's stories, with matched baselines where one exists |
| 6 | intrinsic-dimension | the dimension the macrostate cloud uses (TwoNN and the participation ratio, each checked on clouds of known dimension) against K, for RET and every baseline, on the simulated systems and Pythia's macrostates (raw states beside them) |
| 7 | geometry-retro | retro; the site led by what the saga found; the next saga reviewed with the user and initialized |

