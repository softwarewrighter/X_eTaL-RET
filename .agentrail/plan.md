# experiments

Saga 4 of X_eTaL-RET (docs/plan.md): does RET find the physics when it
matters? Saga 1's deferred experiments. Its step 8 found RET's gas
macrostate the most closed of all representations but carrying no
temperature or momentum. Here the physics is made to matter: a gas
whose energy drives the dynamics (particle collisions), an encoder that
can compute squares (an MLP option), and probes that cannot overfit
(ridge chosen on validation trajectories). The user chose this saga,
then the numbered demos (Saga 5), then closure and geometry (Saga 6),
on 2026-12-04.

Decided (docs/plan.md R1-R16): Tier A (X_eTaL) stays the oracle on
small systems; X_eTaL's matrix product (ask X1) is about 100 ns per
multiply-add at the pinned commit, so larger runs train in Tier B
(ret-model, equal to Tier A to 1e-13 in f64), each checked against Tier
A at a size both run. Scientific hygiene (R10): every setting fixed
before its first number, matched baselines, collapse checks, rollouts
beside no change, negative results kept.

Rules: TDD, cargo build with no warnings and clippy -D warnings before
every commit (CLAUDE.md), finite-difference checks for every backward
function, the causality test for every encoder, docs ASCII-only and
American spellings, a CHANGES line per commit, results with sources in
docs/results.md, commit .agentrail with the work, push to main. Host:
super for every step.

## Steps

1. pins -- move the three pins to their mains; every baseline and the site's engine re-run.
2. collisions -- Systems: the gas with particle-particle collisions; conservation and relaxation measured.
3. tier-b-systems -- the synthetic systems' training in Tier B, equal to Tier A in f64.
4. collision-experiment -- Saga 1's experiment on the collision gas: closure, rollout, probes.
5. mlp-encoder -- an MLP encoder in Tier A and Tier B; the gas experiments repeated with it.
6. validated-probes -- probes with ridge chosen on validation trajectories, more trajectories, a second split seed.
7. experiments-retro -- retro; the site's experiment pages; Saga 5 initialized.
