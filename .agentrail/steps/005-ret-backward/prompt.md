Saga 1 step 5 (toy-ret): ret-backward. Host: either.

Gradients by hand (plan R3) from docs/mathematics.md sections 3-5 (the LayerNorm and GELU formulas were checked numerically in step 2), and the optimizer library.

- In Ret: a backward per layer (MAE with subgradient 0 at 0, dense, LayerNorm, exact GELU, the residual block) and `rt:g_rad` returning (loss, gradient tuple shaped like the student parameters); the teacher gets none. Also return dh (the gradient with respect to the hidden states), which steering will need.
- Library Optim (alias op:): `op:f_initeDiff` (central differences, e = 1e-6), SGD, AdamW exactly as mathematics.md section 4 (betas 0.9/0.999, eps 1e-8, decoupled decay on every parameter), global-norm clipping (max 1.0), warmup then cosine to a floor (0.1), EMA with momentum warmup (0.99 -> 0.996 over u steps).
- Tests: every backward against finite differences (rel < 1e-5) on random tiny inputs with no residual near the L1 kink, plus the kink's subgradient; AdamW, clipping and both schedules against hand-worked values; a training loop (`rt:t_rain` or a demo) whose loss falls on a constructed system with known linear macro-dynamics (z follows a fixed rotation; h is a random linear embedding of z plus noise).
- Collapse watch from the start: log per-dimension variance of z during training and say whether the EMA teacher and the predictor prevent collapse at these sizes (the paper says they suffice; record what happens here either way).
- Demo: the training laboratory: one batch stepped through, each stage's shapes, the loss per epoch as numbers.

Record interpreter timing; if training is too slow, file an X_eTaL ask (speed) and shrink sizes rather than adding native code here. Pages, CHANGES. Commit with .agentrail, complete, push.
