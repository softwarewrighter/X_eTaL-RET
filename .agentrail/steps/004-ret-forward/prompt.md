Saga 1 step 4 (toy-ret): ret-forward. Host: either.

Library Ret (alias rt:), the forward pass of Tier A exactly as docs/mathematics.md section 2 defines it (plan R4, revised: the paper's encoder at depth 0, from docs/paper-analysis.md). Use X_eTaL-tensors' Contract and Neural for matmul and dense where they match the formulas (check the weight convention: mathematics.md uses PyTorch's W [out, in], y = x . W^T + b); do not reimplement them.

- Layers, each a function tested on hand-computed values: dense; LayerNorm with learned scale and shift (biased variance, eps 1e-5) along the last axis, any rank; exact GELU `rt:g_eluExact` (via e_rf; nn:g_elu is the tanh approximation, docs/tensors-asks.md R1).
- Parameters as tuples: encoder (W_e [K, D], b_e, g_e, c_e); predictor (W_1 [H, K], b_1, g_1, c_1, W_2 [H, H], b_2, g_2, c_2, W_3 [K, H], b_3). `rt:i_nit` from a seed and sizes (D, K, H) with PyTorch's default initialization (uniform +-1/sqrt(in), LayerNorm 1 and 0); a parameter count.
- `rt:e_ncode`: [T, D] -> [T, K] and batched [N, T, D] -> [N, T, K]. `rt:p_redict`: [.., K] -> [.., K] (Linear, LN, GELU, one residual block, Linear).
- The EMA teacher: a second encoder tuple, initially a copy of the student; `rt:e_ma m student teacher` (the momentum schedule itself belongs to step 5).
- The loss: mean absolute error between predict(student z at t) and teacher z at t+1, t = 0..T-2, averaged over N, T-1, K; stop-gradient is structural (the teacher is not differentiated) and documented.
- Shape validation with errors naming the shapes (panic-*.xtl with .err baselines).
- Tests: tiny hand-computed cases (D=2, K=2, H=2); LayerNorm output has mean c and the right scale; CAUSALITY (plan R10): changing H after t leaves z_0..z_t identical; EMA with m=1 keeps the teacher, m=0 copies the student; the loss is 0 when the predictor is constructed to map z_t exactly to the teacher's z_(t+1).
- A demo showing the shapes through the pipeline (hidden states -> encoder -> macrostate -> predictor -> predicted macrostate) with sizes and bytes, at Tier A sizes and at Pythia-160M's (d_h 768, d_z 128, predictor 256, 512 tokens), computed, not drawn.
- Library page (it says "RET, encoder depth 0"; names ask R1), README catalog, CHANGES. Commit with .agentrail, complete, push.
