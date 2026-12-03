# explorer

Saga 3 of X_eTaL-RET (docs/plan.md): the trajectory explorer. Recorded
traces replayed in the browser on X_eTaL's own engine (R16): phases
(k-means to 64 clusters, 12 groups), tokens colored by phase, the
macrostate heatmap, a 2-D projection, occupancy, the transition matrix,
predicted against actual trajectories, synchronized animation, two
responses to one question compared, and trace import and export. The
user chose this saga after Saga 2 (2026-12-02).

Decided (docs/plan.md R1-R16; X_eTaL-tensors' T15 as the pattern): the
browser runs X_eTaL's engine from the pinned clone (work/xetal at
XETAL_COMMIT), never a reimplementation, and a conformance test keeps
what it computes equal to the gate's baselines. Fits on large traces
(the phases) are computed natively by Tier B and only their results
published. Only published traces are replayed (the planted-traces
release and new text this project writes or may redistribute; never
Pile text). Publishing the trained RET models needs the user's yes
(declined at Saga 2's end). Scientific hygiene (R10): measured, never
illustrated, unless labeled.

Rules: TDD, cargo build with no warnings and clippy -D warnings before
every commit (CLAUDE.md), tests for every crate, docs ASCII-only and
American spellings, a CHANGES line per commit, results with sources in
docs/results.md, commit .agentrail with the work, push to main. Host:
super for every step.

## Steps

1. engine -- crates/ret-play: X_eTaL's engine with this repository's libraries; conformance.
2. app-shell -- crates/ret-web: the Yew explorer page; a published trace loaded and scrubbed.
3. phases -- `ret phases` (the reference's clustering, checked against it); phases in the browser.
4. views -- heatmap, 2-D projection, synchronized animation.
5. rollout -- predicted against actual in the browser by Ret's predictor (asks before publishing the predictor).
6. two-responses -- two written responses to one question, captured, released, compared.
7. trace-io -- trace import and export in the browser.
8. explorer-retro -- retro; the next saga planned with the user.
