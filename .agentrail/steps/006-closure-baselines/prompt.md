Saga 1 step 6 (toy-ret): closure-baselines. Host: either.

Libraries Closure (cl:) and Baselines (bl:), plan R10.

Closure: MAE, MSE, R^2 = 1 - sum|z - zhat|^2 / sum|z - zbar|^2 for one-step prediction; k-step rollout error (predict from z_t without re-observing, compare with encoded z_(t+k)); per-dimension variance, effective rank (exp of the entropy of normalized singular values or eigenvalues of the covariance, computed by power iteration or a small symmetric eigen solver), and a collapse flag; trajectory-level train/test split from a seed (never by token); linear probes (least squares, ridge) from a representation to target variables with held-out R^2.

Baselines, each producing a [.., K] representation from [.., D] with the SAME predictor architecture trained on top: random projection (seeded Gaussian), PCA (power iteration with deflation, top K), temporal averaging (causal moving average then PCA), linear autoencoder (trained with Optim). Note: R^2 on a representation is only meaningful together with its variance/rank, since a collapsed representation predicts itself trivially; the evaluation reports both.

Tests: R^2 of a perfect predictor is 1 and of the mean is 0; PCA recovers a planted low-rank subspace; the split puts no trajectory in both sets; effective rank of identity-like and rank-1 covariances. Pages, CHANGES. Commit with .agentrail, complete, push.
