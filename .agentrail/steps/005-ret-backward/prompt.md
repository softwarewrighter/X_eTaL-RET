Saga 1 step 5 (toy-ret): ret-backward. Host: either.

Gradients by hand (plan R3), from docs/mathematics.md, and the optimizer library.

- In Ret: a backward function per layer (dense, tanh, the leaky integrator through time, the L1 loss with its subgradient) and `rt:g_rad params target H` returning (loss, gradient tuple shaped like params). The target's parameters receive no gradient.
- Library Optim (alias op:): `op:f_initeDiff` (central differences over every parameter element, for tests), SGD, AdamW (bias correction, decoupled weight decay), global-norm gradient clipping, and the EMA update used by Ret (or moved here; decide and document).
- Tests: every backward against finite differences on random tiny inputs (relative error threshold stated); AdamW against a hand-worked two-step example; a training loop (`rt:t_rain` or a demo program) whose loss decreases on a simple system with a known linear macro-dynamics (construct one: z follows a fixed rotation, H is a random linear embedding of z plus noise).
- Collapse watch from the start: log per-dimension variance of z during training; note whether the EMA target alone prevents collapse at these sizes.
- Demo: the training laboratory (research section 5): one batch stepped through, each stage's shapes, the loss curve as numbers per epoch.

Record interpreter timing; if training is too slow, file an X_eTaL ask (speed) and shrink sizes rather than adding native code here. Pages, CHANGES. Commit with .agentrail, complete, push.
