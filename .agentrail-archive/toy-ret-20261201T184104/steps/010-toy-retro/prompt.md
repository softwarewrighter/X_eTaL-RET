Saga 1 step 10 (toy-ret): toy-retro, trimmed. Host: either.

Decided with the user, 2026-12-01: "native-GPU saga first then plan the others" -- Saga 2 (native: Tier B and Pythia-160M) comes next; the experiments proposed after step 8 (a gas with collisions, an MLP encoder, validated probes) are planned after Saga 2; the numbered demos and the static Pages site are deferred until after Saga 2.

- docs/plan.md: the Saga 1 retro (delivered, what X_eTaL did well, asks filed, what moved, what to watch), and a "Deferred from Saga 1" list (numbered demos, static site, the proposed experiments).
- Saga 2's steps reviewed against docs/paper-analysis.md and docs/trace-format.md, with Host: lines (R13): which steps need the RTX 3090 or the Mac Studio. Note what this machine is (check: uname, sysctl hw.model, GPU) and record it.
- Offers upstream (R5) as asks if settled: Optim to X_eTaL-tensors (AdamW, clip, schedules), PCA/effective rank.
- Gate (and just test-experiments if anything they use changed). Commit with .agentrail, complete with --done, archive the saga (agentrail archive --reason "Saga 1 toy-ret done"), commit, push. Then initialize Saga 2 (agentrail init with its plan; steps added from docs/plan.md), commit, push, and report its first step without starting it.
