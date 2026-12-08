# Changes

Every commit, newest first, grouped by day in Pacific time, as
committed. Each line begins with the commit's time and a category
(`14:05` then `feat`, as below); `scripts/check-changes.py`, in the
gate, checks the form.

Categories: `feat` new capability, `fix` a bug or wrong behavior,
`refactor` structure without behavior change, `test` tests only,
`build` build and tooling, `lib` a library or a change to one, `demo`
an educational demo, `docs` documentation, `plan` saga planning and
reordering, `release` milestone release, `chore` agentrail bookkeeping
(step complete, saga archive), `vendor` a move of a pinned commit
(XETAL_COMMIT, LIBRARIES_COMMIT, TENSORS_COMMIT).

Each entry begins with its commit's time (HH:MM, Pacific), as in
X_eTaL; `scripts/check-changes.py` (in the gate) checks the form.

## Versions

Each version is an annotated tag (`git tag -l --format='%(contents)'
TAG` gives its notes).

## 2026-12-08

- 10:17 `feat` The attention encoder (the paper's depth 1) in Tier A: Ret's `i_nitAttn`, `a_ttnGrad`, `a_ttnTrain` and the rest, rotary frequencies in float32 (`s_ingle`), every gradient against finite differences, causal; Tier B's `init_attn` equal to it in f64 (gradients 2.5e-15, 150 steps 2.4e-12); `ret sweep` gains it; the experiment's settings and reading rules before the first number
- 09:43 `chore` complete Saga 6 step 1 (pins)
- 09:38 `vendor` Pins to the mains of X_eTaL (15bfe83, 50 commits) and X_eTaL-libraries (1f4cb9d); X_eTaL-tensors unchanged (61eeeaa); every baseline, the experiments, the browser demos and web-smoke unchanged; test-experiments skips data writers and empty directories (failing since Saga 4); X1 and X2 not landed
- 08:56 `chore` complete and archive Saga 5 (demos); initialize Saga 6 (geometry), seven steps
- 08:51 `docs` Saga 5 retro (docs/plan.md); the site's home page says the demos run in the browser and what comes next; Saga 6 (closure and geometry) planned with the user: pins, the attention encoder in Tier A, long rollouts, the vector field and fixed points, divergence and recurrence, intrinsic dimension
- 08:38 `docs` CHANGES: the Run button's entry timed as committed (08:38, not 08:40)
- 08:38 `chore` complete Saga 5 step 6 (demos-run)
- 08:38 `feat` The demo pages' Run button: web/ret-run runs a numbered demo in the page with X_eTaL's engine in WebAssembly (01 to 05, 08, 09 and 11, those under 10 s in a browser) and compares its output with the baseline; ret-play embeds the demos and keeps bytes for the published traces (ask X2); `just demo-times` times all twelve in headless Chrome; the page check, the native tests and web-smoke hold the buttons to the recorded times and outputs

## 2026-12-07

- 19:44 `chore` complete Saga 5 step 5 (demos-site)
- 19:40 `feat` the site's demo pages (Saga 5 step 5): pages/demos/, a page per numbered demo (its header, each ### note, its statements and the output each printed) and an index, built by scripts/pages.py from demos/ and the recorded baselines; scripts/demo_lines.py and `just demo-lines` record which lines each statement prints (demos/baselines/*.lines, from a notebook run checked against the baseline); the page check compares every page with its baseline; web-smoke checks the index and demo 12's page in headless Chrome; Demos in the nav and a home card; README, demos/README.md, plan row
- 19:19 `chore` complete Saga 5 step 4 (demos-llm)
- 19:15 `demo` demos 11 llm-trace and 12 boundaries (Saga 5 step 4) on the site's published planted-scene traces and phase fit: Pythia-160M's hidden states beside RET's macrostates (huge tokens, per-token movement, participation ratio); the similarity matrix, the boundary contrast and phases, equal to the native records. `lib` Trace reads the browser form (`p_arseBrowser`, `r_eadBrowser`: f16 and f32 from bytes, the header by key) and the phase fit (`r_eadPhases`), by TDD (tests browser, phases, panic-bad-pack). `test` test-demos runs each demo from demos/; every demo .rgt command rewritten, outputs unchanged. Docs: Trace page and README, trace-format.md, demos/README.md, README, results.md (sections 7, 8 and the speed row), plan row
- 16:36 `chore` complete Saga 5 step 3 (demos-comparison)
- 16:35 `demo` demos 07 baselines, 08 probes, 09 collisions, 10 mlp-encoder (Saga 5 step 3): RET beside PCA, a random projection, averaging and a linear autoencoder; a probe overfitting on 2 trajectories and its ridge chosen on validation; colliding disks against the same gas without collisions (what persists); the MLP encoder trained beside the depth-0 encoder, still no temperature; numbers at demo sizes, labeled so; baselines recorded after review; demos/README.md, results.md speed row, plan row
- 14:22 `chore` complete Saga 5 step 2 (demos-ret)
- 14:19 `demo` demos 04 encoder, 05 predictor-ema, 06 training (Saga 5 step 2): the depth-0 encoder by hand, causality and why K is at least 3; the loss, one gradient step and one EMA update by hand; RET trained on the gas with the loss beside a constant predictor's and the collapse watch; baselines recorded after review; demos/README.md, README, results.md speed row, plan row
- 13:50 `chore` complete Saga 5 step 1 (demos-layout)
- 13:48 `demo` the numbered demos begin (Saga 5 step 1): demos/ with 01 micro-macro, 02 oscillator-chain, 03 closure, each recorded as a reg-rs baseline in demos/baselines/; just demos, just test-demos (in the gate), just bless-demos (scripts/test-demos.sh, adapted from X_eTaL-tensors'); demos/README.md, README, results.md's speed row, the plan (demo 02's description corrected: a linear chain's mode energies are each conserved, not exchanged)
- 13:32 `chore` complete and archive Saga 4 (experiments); initialize Saga 5 (demos), seven steps
- 13:30 `plan` Saga 4's retro; the site's experiments page led by what the four experiments found, the home page and README status updated; Saga 5 (the numbered demos) reviewed with the user: twelve demos from a gas to an LLM trace, static pages plus a Run button in the browser (Saga 4 step 7)
- 12:28 `build` just serve-pages serves on port 4148 (was 8000), the user's request

## 2026-12-06

- 14:16 `chore` complete Saga 4 step 6 (validated-probes)
- 14:16 `feat` the validated-probes experiment, recorded (Saga 4 step 6): part 1, every probe of the first experiment with the ridge fixed and chosen on validation (experiments/{gas,chain}/probes.xtl and their baselines; 44 of 48 gas and 15 of 36 chain numbers change, the far-negative ones to near 0, none across 0.5; the old numbers kept beside the new); part 2, runs/probes (the gas and chain with 100 trajectories at split seeds 1 and 2, the disks and control at split seed 2; 2 h 39 min): the first experiment's conclusions hold, RET at K 16 carries the gas's momentum at 100 trajectories, the collision finding holds at split seed 2 at half the size, the ridge 100 chosen in 369 of 556 probes (said, not repaired); experiments.md section 7, results.md section 14, the site's charts (scripts/site_data.py probes(), site/charts.js titles), the plan row
- 11:16 `feat` probes with the ridge chosen on validation, and the experiment's settings before the first number (Saga 4 step 6): Closure's cl:p_robeChosen (tests/probes.xtl, panic-probe-no-ridge, three mutations caught); ret sweep's probe keeps every ridge's validation and test R^2 beside the choice, equal to Tier A (fixtures/probes.xtl, tests/probes.rs: 21 probes, 1.1e-12; choosing on test data caught); experiments/gas/probes.xtl and chain/probes.xtl (the first experiment's probes again, ridge fixed and chosen); experiments/probes (100-trajectory gas and chain, two split seeds, the collision gases at split seed 2; settings and reading rules); just fixtures-probes, probes-data, probes
- 10:05 `chore` complete Saga 4 step 5 (mlp-encoder)
- 10:02 `feat` MLP encoder experiment recorded (Saga 4 step 5): runs/mlp-encoder (1 h 18 min, CPU f64) on the first experiment's gas, the 16 colliding disks and their control; the MLP encoder carries no temperature anywhere and is never told apart from the depth-0 encoder on it (best seed 0.283, squared states 1.000); on the disks its 20-step rollout gain is higher at every K (means 0.40 to 0.44 against 0.25 to 0.32), partly from a lower no-change score; closure the same or 0.01 lower; no collapse; experiments.md section 6, results.md section 13 (Speed now 14), the site's charts (RET MLP in light purple), site_data.py's sweep tables shared, the home page's status
- 08:41 `feat` MLP encoder in Tier A and Tier B, and the experiment's settings before the first number (Saga 4 step 5): Ret's rt:i_nitMlp, m_lpMacrostates, m_lpGrad (hand-derived, finite-difference checked), m_lpTrain and the rest (a hidden layer GELU(LayerNorm(W_0 h + b_0)) before the depth-0 encoder; tests/mlp.xtl with causality, three mutations caught); fixtures/mlp.xtl; Tier B's encoder and xetal::init_mlp equal to Tier A (init exact, gradients 1.3e-15, 150 steps 1.6e-12); ret sweep's encoders and baselines settings; experiments/mlp-encoder (settings and reading rules)

## 2026-12-05

- 21:48 `chore` complete Saga 4 step 4 (collision-experiment)

- 21:48 `feat` collision experiment recorded (Saga 4 step 4): runs/collisions (1 h 41 min, CPU f64); with collisions RET at K 16 carries some temperature in every seed (0.24 to 0.28) and no baseline does (at most 0.014), without collisions none; one-step closure uninformative at this step (no change 0.83 to 1.00, every predictor ties it); RET's 20-step rollout beats no change at every K with collisions (0.25 to 0.32), no predictor does without; no collapse; experiments.md section 5, results.md section 12 (Speed now 13), the site's experiment charts

- 20:00 `feat` collision experiment's settings, data and tools, before the first number (Saga 4 step 4): experiments/collisions/settings.json and README (16 disks, D 64, 100 trajectories of 120 steps; K 4, 8, 16; RET seeds 1 to 3; closure widths chosen on validation; ridge chosen on validation; rollout beside no change; the gas without collisions as the control); write.xtl (Tier A data); `ret sweep` and ret_model::sweep, equal to Tier A's scores with Tier A's settings, mutation-checked

- 19:35 `chore` complete Saga 4 step 3 (tier-b-systems)

- 19:35 `feat` tier-b-systems (Saga 4 step 3): `ret systems`, the synthetic-system experiment in Tier B on trajectories Tier A writes, every random draw reproduced from Systems' generator; equal to Tier A in f64 (all 56 scores of the gas to 1.6e-10; the printed table Tier A's line for line), Metal f32 within 2.4e-3, mutation-checked; fixtures/scores.xtl writes Tier A's unrounded table; the gas experiment takes 0.84 s against X_eTaL's 158 s

- 08:19 `chore` complete Saga 4 step 2 (collisions)

- 08:19 `lib` collisions (Saga 4 step 2): Systems' gas of colliding disks (d_iskCollide, d_iskStep, d_iskRun, d_iskBatch, k_urtosis, s_hellKurtosis): time-stepped, every touching and approaching pair exchanging its velocities' normal components, exact in momentum and energy; tests by hand, conservation and heating, mutation-checked; error tests; demo gas-collisions; experiments/disks/relax.xtl recorded (results.md section 11): the velocity kurtosis relaxes to the energy shell's -3 / (n + 1) within 1 to 2 collisions per disk, the ideal gas's never moves; ret-play's conformance now counts 9 demos

## 2026-12-04

- 19:41 `chore` complete Saga 4 step 1 (pins)

- 19:41 `vendor` pins (Saga 4 step 1): X_eTaL bcdd353 to dec771e (126 commits), X_eTaL-libraries c7e812e to 98e174e (15), X_eTaL-tensors 711c32f to 61eeeaa (2), each its main; every baseline, the experiments, the Rust workspaces, the site's engine (conformance, wasm32) and web-smoke pass unchanged, nothing reblessed; web/Cargo.lock gains X_eTaL's new crates (the explorer 2.0 to 2.2 MB); ask X1 re-timed and not landed (0.21 s against 0.19 s), R1 still open; the asks docs and plan R8 updated

- 19:22 `chore` complete and archive Saga 3 (explorer); initialize Saga 4 (experiments) with its seven steps

- 19:20 `docs` explorer-retro (Saga 3 step 8): the home page and README now lead with the live explorer (a screenshot of its two similarity matrices for the paper's first story, site/images/explorer.png, what it does, and an Open button); Saga 3's retro in docs/plan.md (delivered, results, what worked, what cost, asks, what moved, what to watch); the next sagas as the user chose them: Saga 4, Saga 1's deferred experiments (pins, a gas with collisions, Tier B training of the synthetic systems, the collision experiment, an MLP encoder, validated probes), Saga 5 the numbered demos, Saga 6 closure and geometry (behavior prediction and steering renumbered 7 and 8)

- 14:38 `chore` complete Saga 3 step 7 (trace-io)

- 14:38 `feat` trace-io (Saga 3 step 7): a trace of your own opened in the explorer and every view replays it, nothing uploaded: the browser form (.rtb) or the text form (one array [N, T, D] or [T, D], and its meta.txt), the latter read by X_eTaL's Trace library in the site's engine (ret-play read_array/write_array/read_meta/write_meta via its in-memory store; tested on the fixtures, round trips and damaged files); shape checks with the reason shown (ret-web io.rs); its PCA fitted in the page (ret_views::Basis::fit, which gives the published numpy bases again, tested); the shown trajectory saved in text form (metadata carrying token ids and scene starts) and the set as .rtb; native traces converted by ret trace to-browser or to-text (docs/trace-format.md, In the explorer); web-smoke ?roundtrip saves the first story and opens it again with the recorded contrast and phase

- 12:42 `chore` complete Saga 3 step 6 (two-responses)

- 12:42 `feat` two-responses (Saga 3 step 6): four responses to one question (sequential, closed form, pairing, a mistake and a backtrack), written here and labeled as written (data/prompts/two_responses.json), prepared (`prepare_data.py two-responses`, segments as scenes), captured and encoded at depth 1 and 0 in work/ (`just two-responses`); `ret compare` (crates/ret-views compare, tested; the CLI end to end) records every pair in runs/two-responses: shared tokens with identical states, the boundary metric with the two as its scenes, best matches, phase share distances; the explorer's third set with a compare view (cross-similarity, both paths, phase strips; web-smoke checks it against the record), its traces in site/data/traces; rollout images only for the planted sets; results.md section 10, experiments.md section 4 (at depth 1 every pair apart, 4 to 27 times the raw states)

## 2026-12-03

- 20:56 `chore` complete Saga 3 step 5 (rollout)

- 20:55 `feat` rollout (Saga 3 step 5): `ret rollout` rolls the trained predictors (step 3,000, depth 1 and 0) out 1 to 16 steps on the twelve planted-scene stories, R^2 per horizon beside no change and against the teacher's targets, one-step errors by step and rollouts in the explorer's PCA plane (crates/ret-model rollout, tested against the predictor applied by hand; the CLI tested end to end); recorded in runs/rollout (`just rollout`); images drawn from the records alone by scripts/rollout_images.py into site/images/rollout and shown in the explorer under "Predicted against actual" (the page check and web-smoke require them); no change beats the depth-1 predictor at every horizon, and every story's largest one-step error is at its first full stop (results.md section 9, experiments.md section 3); ret-views gains medians and unit_rows_about; rendered docs show site images

- 15:14 `chore` complete Saga 3 step 4 (views)

- 15:12 `feat` views (Saga 3 step 4): the live explorer shows the raw hidden states and RET's macrostates at depth 1 and 0 (all six planted-scene traces now in site/data/traces), each as the paper's similarity matrix with the story's boundary contrast, a path in a 2-D PCA (bases fitted natively, site/data/pca.json, since X_eTaL's bl:p_ca takes 3.4 s on the RET rows) and a heatmap of its values; Play (`?play`) moves the cursor with tokens, phase and every view following; crates/ret-views holds the boundary metric (moved from ret-model, re-exported) and the projection, tested against the recorded contrasts and planted.json; explorer.html now redirects to explore/ (redirect pages in pages.py), explorer.js removed; web-smoke checks contrasts, canvases, Play and the redirect

- 14:24 `chore` complete Saga 3 step 3 (phases)

- 14:24 `fix` scripts/check-warnings.sh (just warnings) failed on macOS's bash 3.2 when scripts/check-warnings.skip lists nothing: an empty array expanded under `set -u`; expanded only when set

- 14:24 `feat` phases (Saga 3 step 3): crates/ret-phases, the reference's clustering (training mean, scikit-learn's mini-batch k-means as partial_fit drives it, cosine assignment, average linkage cut into groups, occupancy, transitions, dwells), checked against the reference's own code under scikit-learn and SciPy (reference/python/phases_fixture.py, fixtures/reference/phases; `just phases-fixture`); `ret phases fit` and `assign`; `just phases` fits 64 clusters in 12 groups on TinyStories and NuminaMath macrostates and publishes the fit in site/data/phases; the live explorer colors tokens by cluster or group, assigned in the browser by the same crate, with the story's occupancy, transitions and boundary rates; docs/phases.md, results.md section 8; web-smoke and the page check cover the phases

- 10:21 `chore` complete Saga 3 step 2 (app-shell)

- 10:17 `feat` the live explorer's shell (Saga 3 step 2, app-shell): web/ret-web, a Yew app at explore/ that fetches the planted-scene traces, picks a story, scrubs its tokens with their text and scenes, and runs an X_eTaL expression on the selected RET macrostates through ret-play, the program shown as it ran; the browser form of a trace (crates/ret-pack; `ret trace to-browser` with each token's text from Pythia's tokenizer, `from-browser`; a byte-for-byte round trip, tested), the two macrostate traces in site/data/traces; trunk build in scripts/pages.py (so in the gate and the Pages workflow, which now installs Rust and trunk); `just site-traces`, `web-build`, `web-smoke`; serve-pages serves under the site's base through uv; the root workspace excludes work/ and web/

## 2026-12-02

- 20:20 `build` Rust pinned at 1.100.1 in rust-toolchain.toml (with rustfmt, clippy and the wasm32 target; the user, as in X_eTaL), so every machine and agent builds and lints with one version. `just warnings` (scripts/check-warnings.sh) runs the two never-deferred checks, a warning-free `cargo build --all-targets` and `cargo clippy --all-targets --all-features -- -D warnings`, in every Cargo workspace or those named; `just toolchain-bump [VERSION]` (scripts/toolchain-bump.sh) moves the pin after `rustup update` and runs the check. docs/toolchain.md says how; CLAUDE.md points to it. rust-toolchain.toml said `stable`, which pinned no version; it now names 1.100.1 with the wasm32 target. `scripts/check-warnings.apple` names the root workspace, whose `metal` features build only on macOS: there its clippy runs with every feature, elsewhere with the default ones, as scripts/rust-check.sh does. `just warnings` passes on Linux.
- 18:54 `chore` complete Saga 3 step 1 (engine)
- 18:52 `feat` the site's engine (Saga 3 step 1, engine): web/ret-play, X_eTaL's own engine from the pinned clone with this repository's libraries and the pinned tensor and general libraries embedded, in a Cargo workspace of its own (web/); all eight library demos print their recorded baselines through it (mutation-checked); builds for wasm32-unknown-unknown; `just test-web` (scripts/web-check.sh: fmt, no warnings, clippy, tests, wasm32) in the gate
- 18:47 `plan` Saga 3 revised (the user): no further trace releases (planted-traces-1 kept as is); rollouts computed in the CLI and shown as documents and images, the predictor not run in the browser nor its weights published; steps 2, 5, 6 and 7 reworded
- 18:37 `chore` complete Saga 2 (native) and archive it; Saga 3 (explorer, the browser trajectory explorer) initialized with eight steps
- 18:34 `docs` Saga 2's retro (step 10, native-retro): docs/plan.md's retro (delivered, the result, what worked and cost, asks, what moved, what to watch), Saga 2 done; the planted-scene traces packaged reproducibly for the planted-traces-1 GitHub release (`just release-traces`, scripts/release-traces.sh, 2.7 MB: the paper's six stories and this project's six, raw layer-6 states and RET macrostates at depth 1 and 0, with a README, licenses and SHA256SUMS; data/manifests/release-planted-traces.json), linked from the README and the explorer; Saga 3 (the browser explorer, the user's choice) planned in eight steps; the deferred Saga 1 work moved after it
- 18:12 `docs` CLAUDE.md: no compiler or clippy warnings before any commit or push (the user): fast checks before a commit and slow ones nightly, a test failure may be fixed forward, but `cargo build --all-targets` with no warnings and `cargo clippy --all-targets --all-features -- -D warnings` in every Rust workspace a change touches are never deferred; a warning is fixed, never silenced, and a new Rust release's warnings are fixed first.
- 13:58 `chore` complete Saga 2 step 9 (replicate)
- 13:56 `feat` the replication (Saga 2 step 9, replicate): the paper's Pythia-160M numbers reproduced, boundary contrast 0.621 against 0.643 (within a standard error) and closure 0.941 / 0.934 / 0.916 on the Pile / TinyStories / NuminaMath (test 0.942 / 0.942 / 0.916) against hPCA and raw 0.26-0.60; depth-0 closure 0.57-0.64; not reproduced: the sharpness drop (negative); TinyStories' splits differ (a linear check shows it is the data); docs/experiments.md section 2 results and discussion, docs/results.md section 7 (Speed now 8), plan row 9, README and the site's home page
- 13:01 `build` CHANGES.md in the common form (the user: every repository keeps it the same way): untimed entries given their commit's Pacific time (from git blame) and moved to its day, each day's entries newest first, the header's wording shared; scripts/check-changes.py, the same file in every X_eTaL repository, in the gate and `just check-changes`; CLAUDE.md's rule says so
- 12:54 `docs` README: a link to the Deep Learning blog series (https://blog.softwarewrighter.com/series/#deep-learning), research papers reproduced and analyzed in X_eTaL (the user).
- 12:21 `feat` raw states' closure on the Pile and RET's on NuminaMath (Saga 2 step 9, in progress): the Pile raw 0.264 (test 0.206) against hPCA 0.286 and RET 0.941; NuminaMath RET 0.916 (test 0.916); on the Replication page
- 11:13 `feat` baselines' closure (Saga 2 step 9, in progress): TinyStories hPCA 0.600 (test 0.691), raw 0.583 (test 0.673) against RET's 0.934 (0.942), a gap of 0.33 as the paper's 0.19-0.35; the Pile hPCA 0.286 (test 0.252) against RET's 0.941; on the Replication page; docs/experiments.md section 2 moved after section 1's discussion
- 10:38 `feat` the depth-0 encoder run (Saga 2 step 9, in progress; this project's ablation): 3,000 steps in 3 h 22 min, held-out loss 0.413 against depth 1's 0.163, effective rank 111, no collapse; its boundary contrast 0.154 on the paper's stories (depth 1 0.621, raw 0.082), 0.195 on this project's; record in runs/pythia160m-l6-d0; the explorer's depth toggle is live
- 09:20 `feat` RET closure on the Pile and TinyStories (Saga 2 step 9, in progress): R^2 0.941 / 0.934 on validation, 0.942 / 0.942 on test (widths 64-512, the best by validation; in the paper's 0.908-0.979); on the live site's Replication page; trace manifests for the document sets
- 07:41 `feat` the replication's tools (Saga 2 step 9, in progress): closure as the paper's code measures it (`ret closure`: fresh residual-MLP predictors, Adam 1e-3, early stopping on validation, pooled R^2, plus a test score), hPCA (Jacobi eigenvectors), the planted-boundary contrast (`ret boundary`, equal to the reference's own functions to 1e-12, fixtures/reference/boundary), `ret encode`; the paper's six stories, closure validation/test chunks and TinyStories/NuminaMath documents prepared; first result: boundary contrast RET 0.621 against the paper's 0.643 (raw states 0.082); the explorer shows RET macrostates beside the raw states, a Replication page; paper-analysis corrected (the paper's depth-0 row is, by a later reading, its predictor's)
- 03:05 `feat` the Pythia run on Metal (Saga 2 step 8): 3,000 steps of the paper's configuration in 4 h 23 min on super (6,225 tokens/s, 3.50 s Pythia and 1.71 s RET per step, 1.4 GiB); held-out loss 0.946 to 0.163, no collapse (effective rank 113 to 40 and back to 58); the record in runs/pythia160m-l6, a Training page on the live site, docs/gpu-backends.md and docs/results.md section 6; docs/cuda-lane.md hands the CUDA run to the RTX 3090 lane; step 9's prompt adds RET macrostates to the explorer and a replication page

## 2026-12-01

- 23:05 `fix` the site footer names the development machine that published it (the user: the Actions runner's name is no use): BUILD_HOST, written by the gate on the machine the work is committed from; the timestamp is the commit's time in UTC
- 22:44 `build` Cargo.lock for the previous commit (ret-cli now depends on ret-model; ret-model has tempfile for tests)
- 22:40 `feat` the Pythia run's trainer (Saga 2 step 8, in progress): ret-model's Trainer (a batch per step, the same steps as train), PyTorch-default initialization, the collapse watch (variances, effective rank); `ret train` extracts Pythia-160M's layer-6 states in the loop on Metal; checkpoints in the trace format's naming; prepare_data.py pile-run (192,500 Pile chunks); the site's footer reads build(<host> <short-sha> <timestamp>) (the user's request)
- 21:01 `feat` the live site (Saga 2 step 7, the user's request): GitHub Pages by Actions on every push; a Pythia-160M hidden-state explorer on the planted scenes, charts of every experiment, the docs; README links it
- 20:55 `feat` the paper's encoder (Saga 2 step 6): ret-model runs the causal transformer encoder at any depth, equal to the reference's depth-1 encoder to 1.3e-15 (macrostates, loss, gradients), causal, Metal f32 1.6e-7; parameters by name; README states copyright and license (the user's request)
- 20:47 `feat` capture (Saga 2 step 5): Pythia-160M's layer-6 hidden states natively (crates/ret-capture, ret capture), within 1.9e-6 of the paper's extractor in f32 and 4.3e-4 in Metal f16; streaming ragged traces; just prepare-data and just capture (Pile, TinyStories, NuminaMath, planted scenes; about 9,300 tokens/s on Metal; manifests committed)
- 19:53 `feat` the reference environment (Saga 2 step 4): reference/python (uv) runs the authors' code at 8eccd28; fixtures/reference (Pythia-160M layer-6 hidden states, tiny reference encoders at depth 0 and 1 with gradients); Tier B equals the authors' depth-0 model to 1e-15; the layer-6 hook is output_hidden_states[7]; docs/results.md started (the user's request) and kept by every measuring step (CLAUDE.md)
- 19:27 `feat` Tier A in Rust (Saga 2 step 3): crates/ret-model matches X_eTaL's Tier A to 1.5e-13 or better in f64 (macrostates, loss, every gradient, 3- and 150-step training) and within 3.5e-7 / 1.5e-4 on Metal f32; Candle's gelu_erf backward found 1e-6 off, GELU composed from erf; fixtures gained init/, grad/, steps3/; just parity
- 19:14 `feat` trace files in Rust (Saga 2 step 2): crates/ret-trace (text form exact both ways with X_eTaL's Trace, metadata, native safetensors shards, memory-mapped reading) and the ret command (trace info, to-native, to-text)
- 19:01 `build` the native workspace (Saga 2 step 1): Cargo workspace, crates/ret-backend (device selection), capability tests, Candle 0.11.1 chosen on evidence (docs/gpu-backends.md), Rust checks in the gate, just build / test-rust / capabilities
- 18:40 `plan` Saga 1 retro (Saga 1 step 10): what was delivered and found, what X_eTaL did well and what cost the most, the deferred list, Saga 2 reviewed with hosts (super: M1 Ultra, Metal; CUDA as a lane); offers R2, R3 to X_eTaL-tensors; the docs say plainly that the gas is the paper's analogy and this project's test bed, not an LLM (the user's question)
- 18:37 `lib` the trace format (Saga 1 step 9): docs/trace-format.md (text and native forms, state_dict names, storage arithmetic), Trace (tr:) with exact round trips, fixtures/gas and fixtures/chain (`just fixtures`) checked by tests; Saga 2 put next and step 10 trimmed (the user's choice)
- 17:51 `feat` the first experiment (Saga 1 step 8): experiments/gas and experiments/chain (main and sensitivity), docs/experiments.md; on the gas RET is the most closed (0.79-0.92 vs at most 0.71) but carries no temperature or momentum, even on squared inputs; on the chain nothing separates it; cl:e_valuate; LayerNorm vectorized; speed ask X1; just experiment, test-experiments, bless-experiments
- 17:16 `lib` Closure and Baselines (Saga 1 step 7): the paper's closure protocol (validation-chosen, test-scored), rollout, effective rank, collapse flag, splits by trajectory, a pivoting solver, probes; random projection, PCA, causal averaging, a linear autoencoder; Ret's predictor-only MSE gradient; on known answers closure is 0.998 for the rotator's true points and -0.025 for noise
- 16:47 `lib` Ret's gradients and training, Optim, Systems' rotator (Saga 1 step 6): every backward derived by hand and checked by finite differences (a mutation of LayerNorm's backward is caught); AdamW, clipping and schedules against a Python oracle; rt:t_rain; on the rotator the held-out loss falls 0.884 -> 0.032 with no collapse, and without the EMA too (0.027): the EMA is not what prevents collapse at this size
- 16:03 `docs` docs/ELI5-paper.md and docs/ELI5-project.md (Saga 1 step 5, the user's request): the paper and this project explained simply, linked from the README
- 16:00 `lib` Ret (Saga 1 step 4): the forward pass of Tier A -- linear in PyTorch's layout over Neural's d_ense, LayerNorm, exact GELU, PyTorch-style initialization, the depth-0 encoder, the residual-MLP predictor, the EMA teacher, the L1 loss; checked against an independent plain-Python reference; causality and zero-loss tests; the pipeline demo; step 5 (eli5-docs) inserted at the user's request
- 15:44 `lib` Systems (Saga 1 step 3): a pure Park-Miller generator; the particle gas and its temperature, momentum, wall pressure and density; the oscillator chain, its exact normal modes and energies; batches; 12 baselines, the reference page and two demos
- 14:36 `docs` the paper analysis (Saga 1 step 2): docs/paper-analysis.md from the paper (v3) and the authors' code (8eccd28), docs/mathematics.md with the Tier A gradients (LayerNorm and GELU checked numerically); plan R4 revised to the paper's depth-0 encoder, the closure, prediction and steering protocols corrected; tensors ask R1 (exact GELU); steps 4-6 re-prompted
- 12:52 `build` the scaffold (Saga 1 step 1): pins for X_eTaL (bcdd353), X_eTaL-libraries (c7e812e) and X_eTaL-tensors (711c32f); justfile and scripts adapted from X_eTaL-tensors (scripts/tensors.sh, check-tensors.sh); the library template; the four asks docs; README; CLAUDE.md policy
- 12:48 `plan` docs/plan.md (decisions R1-R16, the library catalog, Sagas 1-6) from the research; Saga 1 toy-ret initialized with agentrail; CLAUDE.md with the agentrail briefing, AGENTS.md linking it
- 12:41 `docs` the research (docs/research.pdf)
