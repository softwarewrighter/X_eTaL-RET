Saga 1 step 4 (toy-ret): ret-forward. Host: either.

Library Ret (alias rt:), the forward pass of Tier A exactly as docs/mathematics.md (step 2) defines it (plan R4; if step 2 changed R4, follow the plan as corrected). Use X_eTaL-tensors' Contract and Neural for matmul, dense and tanh; do not reimplement them.

- Parameters as a tuple of arrays (encoder W_in, lambda or its logit, W_out, b; predictor two dense layers); `rt:i_nit` from a seed, sizes (D, hidden, K) as values; a parameter count.
- `rt:e_ncode`: [T, D] -> [T, K] (and batched [N, T, D] -> [N, T, K]), causal.
- `rt:p_redict`: [.., K] -> [.., K].
- The EMA target: a second parameter tuple; `rt:e_ma tau online target`.
- The loss: L1 between predict(encode_online(H)[t]) and encode_target(H)[t+1] over t = 0..T-2, averaged; stop-gradient is structural (target parameters are not differentiated) and documented.
- Shape validation with errors naming the shapes (panic-*.xtl).
- Tests: hand-computed tiny cases (D=2, K=1); CAUSALITY (plan R10): changing H after t leaves z_0..z_t identical; EMA with tau=1 keeps the target, tau=0 copies online; loss is 0 when predictor and dynamics agree on a constructed example.
- A demo showing the shapes through the pipeline (hidden-state prefix -> encoder -> macrostate -> predictor -> predicted macrostate), with sizes and bytes (the research's 4096/128/512 calculator, computed, not drawn).

Library page, CHANGES. Commit with .agentrail, complete, push.
