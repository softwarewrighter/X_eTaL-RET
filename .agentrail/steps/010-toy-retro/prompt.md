Saga 1 step 9 (toy-ret): toy-retro. Host: either.

- Numbered educational demos (as X_eTaL-tensors did): 01 micro vs. macro, 02 the RET pipeline's shapes, 03 one training step with gradients, 04 finite differences, 05 EMA, 06 closure vs. baselines, 07 what the macrostate learned (probes), each with a reg-rs baseline.
- README tour (what and how only).
- A static GitHub Pages site generated from tracked sources and recorded baselines, adapted from X_eTaL-tensors' scripts/pages.py and publish-pages.sh (plain HTML, every demo drawn beside its recorded output, library reference and source pages, links checked by the gate). Publish only from a clean, pushed main (`just publish`).
- docs/plan.md: Saga 1 retro (delivered, what X_eTaL did well, asks filed, what moved, what to watch); Saga 2's steps reviewed against docs/paper-analysis.md, and the user asked to confirm Saga 2 (or reorder: the explorer of Saga 3 could come first on synthetic traces).
- Offers upstream (R5): Optim, PCA, effective rank to X_eTaL-tensors or X_eTaL-libraries as asks, if they settled.

Gate passes. Commit with .agentrail, complete with --done, archive the saga (`agentrail archive --reason "Saga 1 toy-ret done"`), commit, push.
