# Asks for X_eTaL

What the RET libraries and tools need from X_eTaL that it does not have
yet, and bugs they uncovered (docs/plan.md R9). This repository does
not change X_eTaL: each ask is filed here (and taken to `../X_eTaL`), the
library uses the workaround noted below or waits, and the workaround
is removed when the ask lands in the known-good commit (`XETAL_COMMIT`, now 15bfe83).

Each entry: status (open, filed, landed, dropped), kind (feature, bug,
speed or question), which library or libraries need it, why, a minimal
repro or example, and the workaround in use. Each workaround is also
named on the page of the library that uses it.

| # | Status | Kind | Ask | Libraries | Workaround |
| - | ------ | ---- | --- | --------- | ---------- |
| X1 | open (found 2026-12-01, at bcdd353; re-checked 2026-12-04 at dec771e, not landed: the repro takes 0.21 s against 0.19 s at bcdd353, interleaved runs of the two builds on super; re-checked 2026-12-08 at 15bfe83, not landed: 0.24 to 0.27 s (median of 8, 0.245 s) against 0.24 to 0.29 s (0.265 s) at dec771e, interleaved; re-checked 2026-12-11 at 8e3dd81, not landed: X_eTaL's bench/inner.xtl no longer runs there (it binds y four times; a name is bound once), and the same four products with distinct names take 0.86 s against 0.83 s at 15bfe83, medians of 8 interleaved runs; about 100 ns per multiply-add) | speed | A faster matrix product. `'+ '* i_nner` runs at about 100 ns per multiply-add (X_eTaL's own `bench/inner.xtl`: a 64 by 512 by 64 product in about 0.2 s; measured here the same), so one RET training step on 12 gas trajectories (360 rows, D 24, K 8, a predictor of width 16) takes about 0.3 s, and an experiment with several models takes minutes. A kernel for the `'+ '* i_nner` pattern on Float matrices (a blocked loop over contiguous rows, as the reduce kernels already are) would make Tier A's experiments interactive. Repro: `(64 512 r_eshape 1.0) '+ '* i_nner 512 64 r_eshape 1.0`, timed | Ret, Closure, Baselines (every training loop) | experiments kept small (6 particles, 4 masses, 20 trajectories, 150 training steps) and run outside the default gate (`just test-experiments`) |
| X2 | open (found 2026-12-08, at dec771e; not landed at 15bfe83 or at 8e3dd81, X_eTaL's `Memory` still keeps text only) | feature | A memory store that keeps bytes. `xetal_store::Memory`, the store a host without a file system installs, keeps text only: `put_bytes` refuses bytes that are not UTF-8, so a binary file (a published `.rtb` trace, read by Trace's `l:r_eadBrowser` with `[]N_GETE (path, "latin-1")`) cannot be put in it, and `get_bytes` gives the text's UTF-8, not the bytes. Repro: put the bytes 0 to 255 with `xetal_store::write_bytes` while `Memory` is installed: refused. Wanted: `Memory` keeping what `put_bytes` is given, as the disk store does | Trace (demos 11 and 12 in the browser) | the site's engine (web/ret-play) installs its own store, which keeps files put as bytes beside X_eTaL's `Memory` and gives them back as they are (`ret_play::put_bytes`) |
