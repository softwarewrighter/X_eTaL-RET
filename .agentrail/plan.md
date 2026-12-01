# toy-ret

Saga 1 of X_eTaL-RET (docs/plan.md): Representational Effective
Theory (arXiv 2605.09294) as Tier A -- the whole RET algorithm in
X_eTaL libraries, CPU only -- validated on synthetic systems with
known physics before any LLM is touched (plan R2, R11).

Decided (docs/plan.md R1-R16): no new language features; tensors are
X_eTaL arrays; X_eTaL, X_eTaL-libraries and X_eTaL-tensors used only at
pinned commits (bcdd353, c7e812e, 711c32f); tensor operations from
X_eTaL-tensors' Tensor, Contract and Neural; gradients derived by hand
and checked by finite differences (R3); Tier A is the paper's own
depth-0 configuration -- z_t = LayerNorm(W h_t + b), the residual-MLP
predictor, L1, EMA with warmup, AdamW (R4, revised by step 2); trajectory-level splits, matched baselines, collapse
and causality checks, negative results recorded (R10); docs/research
is not normative, docs/paper-analysis.md governs once written.

Rules: strict TDD, reg-rs baselines, the X_eTaL-tensors library layout,
asks docs instead of hidden workarounds, ASCII-only docs, American
spellings, CHANGES.md line per commit, commit .agentrail with the
work, push to main.

## Steps

1. scaffold -- process, pins, justfile, scripts, templates, asks docs.
2. paper-analysis -- the paper and reference code read; paper-analysis.md, mathematics.md; plan corrected.
3. systems -- Systems (sy:): particle gas, oscillator chain, analytic macrovariables.
4. ret-forward -- Ret (rt:): depth-0 encoder, residual-MLP predictor, exact GELU, EMA teacher, L1 loss, causality test.
5. ret-backward -- backward passes, finite differences, Optim (op:): SGD, AdamW, clipping, schedules, EMA warmup; training loop.
6. closure-baselines -- Closure (cl:, the paper's protocol) and Baselines (bl:).
7. gas-experiment -- does RET rediscover the macrovariables? docs/experiments.md.
8. trace-format -- docs/trace-format.md and the X_eTaL text form.
9. toy-retro -- demos, static site, retro, Saga 2 confirmed.
