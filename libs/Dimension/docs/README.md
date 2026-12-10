# Dimension

The dimension a cloud of states uses: the participation ratio and
TwoNN.

```
"dm:" u_se< "Dimension"
```

Put each library's `src/` directory on `XETAL_PATH` (`just path`
prints them; see the [README](../../../README.md)); `dm:` is the
recommended alias.

A *cloud* is a representation's states: rows of K values, `[N, K]`
(N independent points) or `[N, T, K]` (N trajectories of T states).
The two measures answer different questions:

- The **participation ratio** counts the directions the variance
  spreads over: `(sum of the covariance's eigenvalues)^2 / (sum of
  their squares)`. It is linear: a circle in a plane gives 2, a curved
  sheet more than 2. It needs no eigenvalues: it is `tr(C)^2 / |C|^2`
  (the Frobenius norm).
- **TwoNN** (Facco, d'Errico, Rodriguez and Laio 2017, "Estimating the
  intrinsic dimension of datasets by a minimal neighborhood
  information") is local: from each point's distances to its nearest
  and second-nearest neighbors, `r1 <= r2`, the ratio `mu = r2 / r1`
  follows `F(mu) = 1 - mu^-d` on a cloud of dimension d, so `-ln(1 - F)`
  against `ln mu` is a line through 0 of slope d. A circle gives 1, a
  curved sheet 2.

The states of one trajectory lie along a curve, and their nearest
neighbors are the states just before and after, which says how far
apart the steps are, not what the cloud fills (100 chain trajectories,
a cloud of dimension 8, give 21.7 that way). Another trajectory's two
nearest states are usually consecutive ones, nearly equally far, which
inflates the estimate too. So in an `[N, T, K]` cloud TwoNN takes each
point's neighbors among the other trajectories' states at the same
step: at each step the N states are independent points, and the ratios
of every step are pooled (the same chain gives 6.94).

## Functions

| Function | Type | What |
| -------- | ---- | ---- |
| `dm:p_articipation zs` | `Float -> Float` | the participation ratio of the rows of zs (any rank, the last axis the state), the covariance over all rows (centered, divided by their number): d equal variances give d, one direction 1 |
| `dm:m_us zs` | `Float -> Float` | TwoNN's ratios `r2 / r1` of the cloud zs: the rows of an `[N, K]` cloud as independent points, in order; an `[N, T, K]` cloud step by step, each step's N states as independent points. A point whose nearest is at distance 0 (a duplicate) is left out. Fewer than 3 points (trajectories) is an error |
| `discard dm:t_woNN zs` | `Float -> Float -> Float` | the TwoNN dimension of zs: the ratios sorted, `F_i = i / n`, the first `floor(n (1 - discard))` kept (never the last, where F is 1), the least-squares slope through 0 of `-ln(1 - F)` on `ln mu`. Facco et al. discard 0.1 (the largest ratios are the noisiest). discard is from 0 up to 1 |

## Examples

From `../tests/clouds.xtl`:

```
      dm:p_articipation 4 3 r_eshape 1.0 0.0 0.0 -1.0 0.0 0.0 0.0 1.0 0.0 0.0 -1.0 0.0
2.0
      dm:m_us 5 1 r_eshape 0.0 1.0 3.0 4.0 10.0
3.0 2.0 2.0 3.0 1.1666666666666667
      dm:m_us 3 2 1 r_eshape 0.0 1.0 3.0 10.0 4.0 20.0
1.3333333333333333 3.0 4.0 2.111111111111111 1.1111111111111112 1.9
```

On Gaussian clouds of 1000 points of dimension 1, 2, 4 and 8 in 16
coordinates, `0.1 dm:t_woNN` gives 0.996, 2.128, 3.937 and 8.082, and
`dm:p_articipation` 1.0, 1.999, 3.971 and 7.928. TwoNN reads a uniform
cube of dimension 16 low (about 13 at 1000 points): the estimate needs
more points as the dimension grows.

## Demos

- [`demos/example.xtl`](../demos/example.xtl): a circle at random
  angles (participation ratio 1.98, TwoNN 1.12) and a cube (2.95 and
  3.09), both in 3 coordinates. Points evenly spaced on the circle
  would give every point two equally far neighbors, `mu = 1`, and no
  dimension: TwoNN needs a random sample.

## Provenance

Written for X_eTaL-RET. The participation ratio as in the
neural-manifold literature (Gao, Trautmann, Yu et al. 2017); TwoNN as
in Facco et al. (2017) with their tenth discarded, the neighbors
restricted here to the other trajectories' states at the same step.
