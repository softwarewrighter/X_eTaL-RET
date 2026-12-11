## Saga 7 -- behavior prediction  [ACTIVE: the user chose it, 2026-12-11]

The paper's protocol (docs/paper-analysis.md, Prediction): supervised
RET (Eq. 5: an auxiliary 3-layer MLP head `g_psi` on `z_t`, hidden 256,
`lambda_s = 1`, over the labeled assistant tokens, discarded after
training) and unsupervised RET, read by difference-of-means probes on
`z_t`; baselines logistic regression and difference of means on the
raw states and a causal transformer block trained end to end on them;
balanced accuracy at relative position 0.05 to 0.10 of the response,
seeds 42 to 44, splits by conversation. The user chose (2026-12-11)
one backbone, Qwen2.5-14B-Instruct at layer 23 (the paper's Table 1
configuration: d_z 128, one encoder layer of 40 heads, predictor 512 by
2, 500 steps), in bf16 on super's Metal: about 29 GB, so a
full-precision replication of one of the paper's two backbones, not a
quantized one (Qwen3.5-35B-A3B is left for later). The released
sycophancy data (SYCON-Bench extended, about 14,000 conversations)
stays in work/ with the traces and checkpoints: only derived numbers
and images are published. Then, as the last experiment, X_eTaL coding
outcomes with objective labels (the program parses, type-checks, runs,
passes its tests), predicted from the macrostates: an extension of the
paper, reported as one. Settings and reading rules before every first
number (R10); Tier A the oracle for every new loss, probe and metric.
Host: super for every step; stop any other GPU user before a Metal run.

| Step | Slug | What |
| ---- | ---- | ---- |
| 1 | pins | move XETAL_COMMIT, LIBRARIES_COMMIT and TENSORS_COMMIT to their mains (a `vendor` commit; every baseline, the demos, the experiments, the Rust workspaces, the site's engine and web-smoke re-run; whatever changed explained); X1, X2, R1 and L1 status recorded |
| 2 | sycophancy-data | the released dataset (its license and provenance checked, fetched into work/, never published) read as the authors' code reads it: the conversations, their turns, the labels and which tokens carry them; the split by conversation; counts against the paper's (6,914 false presupposition, 7,161 debate) |
| 3 | qwen-forward | Qwen2.5-14B-Instruct's forward in Tier B (bf16 on Metal), its layer-23 hidden states equal to the reference (transformers in reference/python) within a stated tolerance on a few conversations; memory and speed measured |
| 4 | supervision | Tier A: the supervised loss (Eq. 5) and its backward against finite differences, difference-of-means probes and balanced accuracy, logistic regression; Tier B equal in f64; checked on a simulated system with a known binary label (settings first) |
| 5 | sycophancy-capture | the layer-23 states of every conversation captured into work/ (natural lengths), the storage and time measured; only derived numbers published |
| 6 | sycophancy-prediction | unsupervised and supervised RET at the paper's configuration, seeds 42 to 44, against the raw-state baselines; balanced accuracy at 0.05 to 0.10 of the response, by dataset; settings and reading rules committed before the first number; beside the paper's figures where they can be read |
| 7 | coding-outcomes | X_eTaL programs written by the backbone for tasks with tests, labeled by whether each parses, type-checks, runs and passes; RET's macrostates and the baselines predicting the label from early in the response (an extension, settings first) |
| 8 | behavior-retro | retro; the site and README led by what the saga found; the next saga reviewed with the user and initialized |
