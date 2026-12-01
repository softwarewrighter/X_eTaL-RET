Saga 1 step 6 (toy-ret): closure-baselines. Host: either.

Libraries Closure (cl:) and Baselines (bl:), plan R10, docs/mathematics.md section 6, docs/paper-analysis.md "Closure".

Closure, the paper's protocol: for a frozen representation r (shape [N, T, K]), train a fresh predictor of Ret's predictor form (no encoder) with MSE to map r_t to r_(t+1), for each width in a sweep, with early stopping on a validation split; report the best held-out R^2 = 1 - SS_res / SS_tot summed over dimensions (per-dimension means). Also MAE and MSE, k-step rollout error, per-dimension variance, effective rank (exp of the entropy of the normalized covariance eigenvalues; a small symmetric eigen solver or power iteration with deflation), a collapse flag, trajectory-level train/validation/test splits from a seed (never by token), and linear probes (least squares, ridge) from a representation to target variables with held-out R^2.

Baselines, each producing [.., K] from [.., D] and scored by the same protocol: raw states (K = D, where D is small), random projection (seeded Gaussian), PCA to K (the paper's hPCA), temporal averaging (causal moving average then PCA), a linear autoencoder (trained with Optim). R^2 is always reported beside variance and effective rank: a collapsed representation predicts itself trivially.

Tests: R^2 of a perfect predictor is 1 and of the mean is 0; PCA recovers a planted low-rank subspace; the split puts no trajectory in two sets; effective rank of identity-like and rank-1 covariances. Pages, CHANGES. Commit with .agentrail, complete, push.
