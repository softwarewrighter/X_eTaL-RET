# Baselines

The representations RET must beat: raw states, random projection, PCA,
causal averaging, a linear autoencoder.

```
"bl:" u_se< "Baselines"
```

Put each library's `src/` directory on `XETAL_PATH` (`just path`
prints them; see the [README](../../../README.md)); `bl:` is the
recommended alias. Baselines imports Ret, Optim, Closure and Systems.

A learned macrostate means something only beside simpler
representations of the same size, scored the same way. Each baseline
maps hidden states `[.., D]` to `[.., K]`, is fitted on training
trajectories only, and is scored by Closure with the same predictor as
RET. The raw states themselves (K = D, when D is small) need no
function. The RET paper's baselines are raw states, PCA (its "hPCA")
and sparse autoencoders; random projection, causal averaging and the
linear autoencoder are this project's additions.

## Functions

| Function | Type | What |
| -------- | ---- | ---- |
| `n bl:g_aussian seed` | `Int -> Int -> Float` | n standard normal values (Box-Muller from Systems' generator) |
| `(d, k) bl:r_andomProjection seed` | `(Int, Int) -> Int -> Float` | a k by d matrix of normal values over `sqrt k` |
| `w bl:a_pply x` | `Num a => Float -> a -> Float` | `x . w^T` along x's last axis |
| `k bl:p_ca x` | `Int -> Float -> (Float, Float)` | (the mean; the top k principal components, orthonormal rows) of x's rows |
| `(mean, components) bl:p_roject x` | `(Float, Float) -> Float -> Float` | x centered and projected: `[.., d]` to `[.., k]` |
| `w bl:s_mooth hs` | `Int -> Float -> Float` | each state replaced by the mean of the last w steps up to it (fewer at the start), along time, for `[N, T, D]` or `[T, D]` |
| `(k, steps, lr, seed) bl:a_utoencoder x` | `(Int, Int, Float, Int) -> Float -> ((Float, Float), Float)` | a linear autoencoder `x -> z -> x_hat` through k, trained by AdamW on the reconstruction's MSE (gradients by hand); gives (the encoder `(we, be)` for `rt:l_inear`, the final error) |

## Examples

From `../tests/examples.xtl`:

```
      2 bl:s_mooth 4 1 r_eshape 1.0 3.0 5.0 9.0
1.0
2.0
4.0
7.0
      (mu, v) := 1 bl:p_ca 4 2 r_eshape 1.0 1.0 2.0 2.0 3.0 3.0 4.0 4.0
      mu
2.5 2.5
```

## What the tests check

- 20,000 normal values with mean and variance within 0.03 of 0 and 1.
- PCA on 50 points of a planted 2-dimensional subspace of 6 (plus
  noise 0.001): orthonormal components whose span contains the planted
  directions (to 0.01), the mean, reconstruction within the noise.
- The causal average by hand, for a batch and a trajectory; a window
  of 1 changes nothing.
- The linear autoencoder reconstructs the planted data within 1% of
  its variance.

## Demos

- [`demos/planted.xtl`](../demos/planted.xtl): planted 2-dimensional
  data reduced three ways. PCA, the autoencoder and even a random
  projection keep nearly all of it (errors 0.0026%, 0.0034% and
  0.0050% of the variance): when data lies on a plane, almost any
  2-dimensional view can be undone. Reconstruction alone cannot rank
  representations; closure and probes on held-out trajectories can.

## Provenance

Written for X_eTaL-RET. Box-Muller: Box and Muller, "A note on the
generation of random normal deviates" (1958); random projection: the
Johnson-Lindenstrauss lemma; PCA and the linear autoencoder (whose
optimum spans the principal subspace: Baldi and Hornik, 1989) are
textbook.
