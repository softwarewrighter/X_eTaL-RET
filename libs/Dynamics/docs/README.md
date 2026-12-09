# Dynamics

The dynamics a predictor defines: its field, fixed points by Newton's
method, and the eigenvalues of a general real matrix.

```
"dy:" u_se< "Dynamics"
```

Put each library's `src/` directory on `XETAL_PATH` (`just path`
prints them; see the [README](../../../README.md)); `dy:` is the
recommended alias. Dynamics imports Closure (for its `s_olve`).

A *map* is a function `f` from a state (a vector of K values) to the
next one, and its *Jacobian* a function `j` from a state to the K by K
matrix of derivatives (row i: output i). Nothing here knows what the
map is. For a trained predictor (Ret's form) they are

```
f := '{ z -> pred rt:p_redict z }
j := '{ z -> pred rt:j_acobian z }
```

`f` must also map every row of a matrix of states (as `rt:p_redict`
does) for `f_ield` and `a_long`. Pass both quoted (`'f`).

## Functions

### Eigenvalues

| Function | Type | What |
| -------- | ---- | ---- |
| `dy:e_igenvalues a` | `Num a => a -> Float` | the eigenvalues of a real square matrix (symmetric or not), one row each, (real part, imaginary part): the largest in size first, then by real part, then by imaginary part (a complex pair's positive part first). The QR iteration with Francis double shifts, done explicitly after a reduction to Hessenberg form (Householder), LAPACK's exceptional shifts at every 10th step without a deflation; an item counts as 0 below 1e-13 times the matrix's length; 300 steps without a deflation stop with an error |
| `dy:m_oduli e` | `Float -> Float` | each eigenvalue's size |
| `dy:s_pectralRadius a` | `Num a => a -> Float` | the largest size of a's eigenvalues |
| `dy:c_lassify e` | `Float -> (Char, Int)` | a fixed point's kind from its Jacobian's eigenvalues: "attracting" when every size is below 1, "repelling" when every one is above 1, else "saddle" (a size of exactly 1 counts as neither); and how many are above 1 |

### The field and fixed points

| Function | Type | What |
| -------- | ---- | ---- |
| `'f dy:f_ield zs` | `(a -> a) -> a -> a` | the field `v(z) = f(z) - z` at the states zs |
| `'f dy:a_long r` | `(Float -> Float) -> Float -> (Float, Float)` | along trajectories r (`[N, T, K]`), the field `v(z_t)` against the step taken, `z_(t+1) - z_t`: (the mean cosine of their angle, 0 where either is 0; the length ratio, `sqrt(sum |v|^2 / sum |d|^2)`) |
| `('f, 'j, steps, tol) dy:n_ewton z0` | `(...) -> Float -> (Float, Float, Int, Int)` | Newton's method for `f(z) = z` from z0: `z - (J(z) - I)^-1 (f(z) - z)` until `|f(z) - z| <= tol (1 + |z|)`, at most `steps` times (stopped when `|z|` passes 1e8). Gives (z, the residual, the steps taken, 1 when it converged). A singular `J(z) - I` stops with Closure's error |
| `('f, 'j, steps, tol, merge) dy:f_ixedPoints starts` | `(...) -> Float -> (Float, Int, Int)` | Newton from every row of starts; a converged end within `merge (1 + |z|)` of one already found is the same point. Gives (the distinct fixed points, rows in the order found; how many starts reached each; how many converged) |
| `dy:s_ample (n, s)` | `(Int, Int) -> Int` | s indices spread evenly over 1 to n, `1 + (i n) div s` for i from 0 (all of 1 to n when n <= s) |

## Examples

From `../tests/eigen.xtl`, `../tests/stall.xtl` and `../tests/fixed.xtl`:

```
      dy:e_igenvalues 3 3 r_eshape 0.5 0.0 0.0 0.0 3.0 0.0 0.0 0.0 -1.0
 3.0 0.0
-1.0 0.0
 0.5 0.0
      dy:s_ample (10, 4)
1 3 6 8
```

The map `(x + 0.5 (x - x^3), 0.5 y)` has fixed points at x = -1, 0
and 1: from seven starts, `dy:f_ixedPoints` finds all three, the outer
two attracting (eigenvalues 0 and 0.5) and the middle a saddle (1.5 and
0.5).

## Demos

- [`demos/spiral.xtl`](../demos/spiral.xtl): a map that turns and
  shrinks about a point; Newton's method finds the point from four
  starts, its eigenvalues (0.9 at +-0.4) say it attracts, and a
  trajectory agrees with the map's field.

## Provenance

Written for X_eTaL-RET. The eigenvalues are the textbook QR algorithm
(a Householder reduction to Hessenberg form, then Francis's double
shift and the exceptional shifts of LAPACK's dlahqr, each step done
explicitly as Q' A Q), written here because the pinned Matrix library
has eigenvalues of symmetric matrices only (docs/libraries-asks.md);
Tier B (`ret_model::dynamics`) runs the same steps. Run on the full
matrix without the reduction, the corner's shifts stalled on a trained
predictor's 16 by 16 Jacobian (60 steps with 11 rows left); with it
that matrix needs at most 4 steps a deflation. With exceptional
shifts only at steps 10 and 20 (EISPACK's, as first written), the
shifts cycled on another trained predictor's 4 by 4 Jacobian (two
complex pairs, the corner's shifts real); LAPACK's, at every 10th
step, resolve it in 23. `../tests/stall.xtl` keeps both matrices.
