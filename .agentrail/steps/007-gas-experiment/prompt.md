Saga 1 step 7 (toy-ret): gas-experiment. Host: either.

The first experiment (plan R11): does Tier A RET rediscover the known macrovariables of the Systems library, and is its macrostate more closed than the baselines'?

- experiments/gas/ and experiments/oscillators/: X_eTaL programs that generate data (seeds and sizes recorded), split by trajectory, train RET and each baseline with matched predictors, and print every metric. Each experiment program has a reg-rs baseline of its (deterministic, seeded) output so the numbers in the docs are reproducible.
- Questions, each answered with numbers: held-out one-step and k-step closure (R^2) for RET vs. random projection, PCA, temporal averaging, linear autoencoder; linear-probe R^2 from each representation to temperature, pressure, momentum (gas) and normal-mode energies (oscillators); variance and effective rank (collapse?); sensitivity to K and to the EMA tau.
- docs/experiments.md: setup, table of results, what they mean, and what did not work. Negative results are results (R10); do not tune on the test split.
- If RET fails to beat the baselines, investigate briefly (lambda, K, horizon, sizes), record what was tried, and propose next actions in the plan rather than expanding scope.

Pages (a results page with numbers from the baselines only), CHANGES. Commit with .agentrail, complete, push.
