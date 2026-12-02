Saga 1 step 1 (toy-ret): scaffold. Host: either.

Give X_eTaL-RET the process X_eTaL-tensors uses (read ../X_eTaL-tensors: CLAUDE.md, justfile, scripts/, templates/, docs/plan.md T8-T12), adapted here per docs/plan.md R5, R8, R9, R15:

- CLAUDE.md: complete the repo-specific policy below the agentrail markers (keep the markers; rerun `agentrail instructions apply` if needed). AGENTS.md stays a symlink.
- Pins (R8): XETAL_COMMIT bcdd3530491d7277014cd650c65fa644c01e339c, LIBRARIES_COMMIT c7e812e5002c936f3cecdea1fa65dff772ea7119, TENSORS_COMMIT 711c32f2cdf2b265d8c09107acd64c90e8c1ef70 (full SHAs). `just xetal`, `just libraries`, `just tensors` clone into work/ (gitignored) and build bin/xetal; scripts/xt puts our libs/, X_eTaL-tensors' Tensor, Contract, Neural, and X_eTaL-libraries' Check (with what it imports) on XETAL_PATH. Verify with `just eval` on an nn: and ct: expression.
- justfile + scripts (adapted, not depended on): eval, path, libs, new-lib, run, demo, show, types, test, test-lib, bless, gate; check-spelling.py, check-changes.py, sw-markdown-checker on docs. Python only through uv.
- templates/Library (libs/<Name>/src, tests with types.rgt, docs/README.md, demos, README.md); `just new-lib` uses it.
- docs/xetal-asks.md, docs/tensors-asks.md, docs/libraries-asks.md, docs/extensions-asks.md (empty tables with the R9 columns).
- README.md (what RET is, Tier A/B, status, how to build), CHANGES.md (first lines), .gitignore (work/, bin/, target/, pages/, reg *.tdb*, .venv).
- Self-test: a trivial placeholder library is NOT added; instead `just gate` must pass on an empty libs/ (it checks pins build, spelling, CHANGES form, markdown).

TDD where code exists (gate scripts tested on a bad CHANGES line, a British spelling). Commit with .agentrail, complete, push.
