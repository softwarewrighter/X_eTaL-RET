//! The dynamics a predictor defines (X_eTaL's Dynamics library, and
//! Ret's `j_acobian`, in Tier B): the predictor's Jacobian by autodiff,
//! the eigenvalues of a general real matrix by the same explicit QR
//! iteration with Francis double shifts, the field `v(z) = F(z) - z`
//! along trajectories, fixed points by Newton's method from many
//! starts and their kinds. Step for step as Tier A, so the summaries
//! agree (tests/systems.rs in ret-cli, line for line), with one
//! difference: a singular `J(z) - I` ends that start as not converged,
//! where Tier A's `s_olve` stops the program.

use anyhow::{Result, bail};
use candle_core::{DType, Device, Var};

use crate::forward::predict;
use crate::params::Params;
use crate::systems::{Stack, host, solve, tensor};

// ------------------------------------------------------------ the map

/// The predictor's next state for each row of `z` (`rows` by `k`).
pub fn apply(p: &Params, z: &[f64], k: usize, dev: &Device, dtype: DType) -> Result<Vec<f64>> {
    host(&predict(p, &tensor(z, &[z.len() / k, k], dev, dtype)?)?)
}

/// `pred rt:j_acobian z`: the predictor's Jacobian at `z`, `k` by `k`,
/// row `i` the derivatives of output `i`, by autodiff: the state
/// repeated `k` times, the outputs weighted by the identity, one
/// backward pass.
pub fn jacobian(p: &Params, z: &[f64], dev: &Device, dtype: DType) -> Result<Vec<f64>> {
    let k = z.len();
    let zs: Vec<f64> = (0..k).flat_map(|_| z.iter().copied()).collect();
    let v = Var::from_tensor(&tensor(&zs, &[k, k], dev, dtype)?)?;
    let eye = tensor(&identity(k), &[k, k], dev, dtype)?;
    let loss = (predict(p, v.as_tensor())? * eye)?.sum_all()?;
    let g = loss.backward()?;
    match g.get(v.as_tensor()) {
        Some(t) => host(t),
        None => bail!("the predictor's output does not depend on its input"),
    }
}

fn identity(n: usize) -> Vec<f64> {
    (0..n * n)
        .map(|i| if i / n == i % n { 1.0 } else { 0.0 })
        .collect()
}

fn mul(a: &[f64], b: &[f64], n: usize) -> Vec<f64> {
    let mut c = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            c[i * n + j] = (0..n).map(|l| a[i * n + l] * b[l * n + j]).sum();
        }
    }
    c
}

fn norm(v: &[f64]) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}

// -------------------------------------------------------- eigenvalues

/// One eigenvalue, (real part, imaginary part).
pub type Eigen = (f64, f64);

/// The eigenvalues of a 2 by 2 matrix: a real pair larger first, a
/// complex pair with the positive imaginary part first.
fn two(a: f64, c: f64, u: f64, d: f64) -> [Eigen; 2] {
    let p = 0.5 * (a + d);
    let q = 0.5 * (a - d);
    let disc = q * q + c * u;
    if disc >= 0.0 {
        [(p + disc.sqrt(), 0.0), (p - disc.sqrt(), 0.0)]
    } else {
        let w = (-disc).sqrt();
        [(p, w), (p, -w)]
    }
}

/// The orthogonal factor of `m = Q R`, by Householder reflections.
fn qr(mut a: Vec<f64>, n: usize) -> Vec<f64> {
    let mut q = identity(n);
    for j in 0..n.saturating_sub(1) {
        let x: Vec<f64> = (0..n)
            .map(|i| if i >= j { a[i * n + j] } else { 0.0 })
            .collect();
        let nx = norm(&x);
        if nx < 1e-300 {
            continue;
        }
        let sg = if x[j] < 0.0 { -1.0 } else { 1.0 };
        let mut v = x;
        v[j] += sg * nx;
        let f = 2.0 / v.iter().map(|x| x * x).sum::<f64>();
        let va: Vec<f64> = (0..n)
            .map(|c| (0..n).map(|r| v[r] * a[r * n + c]).sum())
            .collect();
        for r in 0..n {
            for c in 0..n {
                a[r * n + c] -= f * v[r] * va[c];
            }
        }
        let qv: Vec<f64> = (0..n)
            .map(|r| (0..n).map(|c| q[r * n + c] * v[c]).sum())
            .collect();
        for r in 0..n {
            for c in 0..n {
                q[r * n + c] -= f * qv[r] * v[c];
            }
        }
    }
    q
}

/// `a` reduced to upper Hessenberg form by Householder similarities
/// (Dynamics' `h:h_essenberg`): the same eigenvalues.
fn hessenberg(mut a: Vec<f64>, n: usize) -> Vec<f64> {
    for k in 0..n.saturating_sub(2) {
        let x: Vec<f64> = (0..n)
            .map(|i| if i > k { a[i * n + k] } else { 0.0 })
            .collect();
        let nx = norm(&x);
        if nx < 1e-300 {
            continue;
        }
        let sg = if x[k + 1] < 0.0 { -1.0 } else { 1.0 };
        let mut v = x;
        v[k + 1] += sg * nx;
        let f = 2.0 / v.iter().map(|x| x * x).sum::<f64>();
        let va: Vec<f64> = (0..n)
            .map(|c| (0..n).map(|r| v[r] * a[r * n + c]).sum())
            .collect();
        for r in 0..n {
            for c in 0..n {
                a[r * n + c] -= f * v[r] * va[c];
            }
        }
        let av: Vec<f64> = (0..n)
            .map(|r| (0..n).map(|c| a[r * n + c] * v[c]).sum())
            .collect();
        for r in 0..n {
            for c in 0..n {
                a[r * n + c] -= f * av[r] * v[c];
            }
        }
    }
    a
}

/// `dy:e_igenvalues a`: the eigenvalues of the real `n` by `n` matrix
/// `a` (row-major), the largest in size first, then by imaginary part,
/// then real part, both descending. The QR iteration with Francis
/// double shifts, done explicitly on the whole leading block after a
/// reduction to Hessenberg form, an item counted as 0 below 1e-13 times
/// `a`'s length; LAPACK's exceptional shifts at every 10th step without
/// a deflation, 300 such steps an error.
pub fn eigenvalues(a: &[f64], n: usize) -> Result<Vec<Eigen>> {
    if a.len() != n * n {
        bail!(
            "e_igenvalues takes a square matrix: {} values for {n} by {n}",
            a.len()
        );
    }
    let tol = 1e-13 * norm(a);
    let mut h = hessenberg(a.to_vec(), n);
    let mut m = n;
    let mut its = 0;
    let mut out = Vec::with_capacity(n);
    let lead = |h: &[f64], m: usize, to: usize| -> Vec<f64> {
        (0..to)
            .flat_map(|i| h[i * m..i * m + to].to_vec())
            .collect()
    };
    loop {
        let at = |i: usize, j: usize| h[i * m + j];
        match m {
            0 => break,
            1 => {
                out.push((at(0, 0), 0.0));
                break;
            }
            2 => {
                out.extend(two(at(0, 0), at(0, 1), at(1, 0), at(1, 1)));
                break;
            }
            _ => {}
        }
        let off1 = (0..m - 1).map(|j| at(m - 1, j).abs()).fold(0.0, f64::max);
        if off1 <= tol {
            out.push((at(m - 1, m - 1), 0.0));
            h = lead(&h, m, m - 1);
            m -= 1;
            its = 0;
            continue;
        }
        let off2 = (m - 2..m)
            .flat_map(|i| (0..m - 2).map(move |j| (i, j)))
            .map(|(i, j)| at(i, j).abs())
            .fold(0.0, f64::max);
        if off2 <= tol {
            out.extend(two(
                at(m - 2, m - 2),
                at(m - 2, m - 1),
                at(m - 1, m - 2),
                at(m - 1, m - 1),
            ));
            h = lead(&h, m, m - 2);
            m -= 2;
            its = 0;
            continue;
        }
        if its >= 300 {
            bail!("e_igenvalues: the QR iteration did not converge in 300 steps");
        }
        let (c11, c12, c21, c22) = (
            at(m - 2, m - 2),
            at(m - 2, m - 1),
            at(m - 1, m - 2),
            at(m - 1, m - 1),
        );
        let ex = if its > 0 && its % 10 == 0 { 1.0 } else { 0.0 };
        let w = at(m - 1, m - 2).abs() + at(m - 2, m - 3).abs();
        let b = 0.75 * w + at(m - 1, m - 1);
        let s = ex * (2.0 * b) + (1.0 - ex) * (c11 + c22);
        let t = ex * (b * b + 0.4375 * w * w) + (1.0 - ex) * (c11 * c22 - c21 * c12);
        let hh = mul(&h, &h, m);
        let mm: Vec<f64> = (0..m * m)
            .map(|i| {
                let e = if i / m == i % m { 1.0 } else { 0.0 };
                hh[i] - (s * h[i] - t * e)
            })
            .collect();
        let q = qr(mm, m);
        let qt: Vec<f64> = (0..m * m).map(|i| q[(i % m) * m + i / m]).collect();
        h = mul(&qt, &mul(&h, &q, m), m);
        its += 1;
    }
    out.sort_by(|a, b| {
        modulus(*b)
            .total_cmp(&modulus(*a))
            .then(b.1.total_cmp(&a.1))
            .then(b.0.total_cmp(&a.0))
    });
    Ok(out)
}

/// An eigenvalue's size.
pub fn modulus(e: Eigen) -> f64 {
    (e.0 * e.0 + e.1 * e.1).sqrt()
}

/// `dy:s_pectralRadius a`.
pub fn spectral_radius(a: &[f64], n: usize) -> Result<f64> {
    Ok(eigenvalues(a, n)?.first().map_or(0.0, |e| modulus(*e)))
}

/// A fixed point's kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Attracting,
    Saddle,
    Repelling,
}

impl Kind {
    pub fn label(self) -> &'static str {
        match self {
            Kind::Attracting => "attracting",
            Kind::Saddle => "saddle",
            Kind::Repelling => "repelling",
        }
    }
}

/// `dy:c_lassify e`: (the kind, how many sizes are above 1).
pub fn classify(e: &[Eigen]) -> (Kind, usize) {
    let up = e.iter().filter(|x| modulus(**x) > 1.0).count();
    let down = e.iter().filter(|x| modulus(**x) < 1.0).count();
    let kind = if down == e.len() {
        Kind::Attracting
    } else if up == e.len() {
        Kind::Repelling
    } else {
        Kind::Saddle
    };
    (kind, up)
}

// ---------------------------------------------------------- the field

/// `'f dy:a_long r`: along every trajectory of `r`, the field
/// `v(z_t) = f(z_t) - z_t` against the step taken: (the mean cosine, 0
/// where either is 0; the length ratio).
pub fn along(f: impl Fn(&[f64]) -> Result<Vec<f64>>, r: &Stack) -> Result<(f64, f64)> {
    along_all(f, std::slice::from_ref(r))
}

/// [`along`] over several sets of trajectories (stories of different
/// lengths), pooled.
pub fn along_all(f: impl Fn(&[f64]) -> Result<Vec<f64>>, rs: &[Stack]) -> Result<(f64, f64)> {
    let (mut cs, mut sv, mut sd, mut n) = (0.0, 0.0, 0.0, 0usize);
    for r in rs.iter().filter(|r| r.t > 1) {
        let (c, v, d, m) = along_sums(&f, r)?;
        (cs, sv, sd, n) = (cs + c, sv + v, sd + d, n + m);
    }
    Ok((cs / n as f64, (sv / sd).sqrt()))
}

/// The sums of [`along`] on one set: cosines, |v|^2, |d|^2, rows.
fn along_sums(
    f: &impl Fn(&[f64]) -> Result<Vec<f64>>,
    r: &Stack,
) -> Result<(f64, f64, f64, usize)> {
    let k = r.k;
    let z = r.window(0, r.t - 1);
    let next = r.window(1, r.t - 1);
    let fz = f(&z)?;
    let (mut cs, mut sv, mut sd) = (0.0, 0.0, 0.0);
    let rows = z.len() / k;
    for i in 0..rows {
        let a = i * k;
        let v: Vec<f64> = (0..k).map(|j| fz[a + j] - z[a + j]).collect();
        let d: Vec<f64> = (0..k).map(|j| next[a + j] - z[a + j]).collect();
        let (nv, nd) = (norm(&v), norm(&d));
        if nv > 0.0 && nd > 0.0 {
            cs += v.iter().zip(&d).map(|(x, y)| x * y).sum::<f64>() / (nv * nd);
        }
        sv += nv * nv;
        sd += nd * nd;
    }
    Ok((cs, sv, sd, rows))
}

// ------------------------------------------------------- fixed points

/// What Newton's method reached from one start.
#[derive(Clone, Debug, PartialEq)]
pub struct Newton {
    pub z: Vec<f64>,
    pub residual: f64,
    pub steps: usize,
    pub converged: bool,
}

/// How Newton's method runs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NewtonSettings {
    /// The most steps from one start.
    pub steps: usize,
    /// Converged when `|f(z) - z| <= tol (1 + |z|)`.
    pub tol: f64,
    /// Two ends within `merge (1 + |z|)` are one point.
    pub merge: f64,
}

/// `(f, j, steps, tol) dy:n_ewton z0`: Newton's method for `f(z) = z`,
/// each step shortened until the residual falls ([`back`]); a start
/// where no shortening lowers it is stuck, not converged.
pub fn newton(
    f: &impl Fn(&[f64]) -> Result<Vec<f64>>,
    j: &impl Fn(&[f64]) -> Result<Vec<f64>>,
    s: &NewtonSettings,
    z0: &[f64],
) -> Result<Newton> {
    let k = z0.len();
    let mut z = z0.to_vec();
    let (mut res, mut steps, mut done) = (0.0, 0, 0i8);
    for _ in 0..s.steps {
        if done != 0 {
            continue;
        }
        let fz = f(&z)?;
        let r: Vec<f64> = fz.iter().zip(&z).map(|(a, b)| a - b).collect();
        let nr = norm(&r);
        res = nr;
        if nr <= s.tol * (1.0 + norm(&z)) {
            done = 1;
            continue;
        }
        if norm(&z) > 1e8 {
            done = -1;
            continue;
        }
        let mut a = j(&z)?;
        for i in 0..k {
            a[i * k + i] -= 1.0;
        }
        let Ok(dz) = solve(&a, &r, k, 1) else {
            done = -1;
            continue;
        };
        match back(f, &z, &dz, nr)? {
            Some(z1) => {
                z = z1;
                steps += 1;
            }
            None => done = -1,
        }
    }
    if done == 0 {
        let fz = f(&z)?;
        let nr = norm(&fz.iter().zip(&z).map(|(a, b)| a - b).collect::<Vec<_>>());
        let ok = nr <= s.tol * (1.0 + norm(&z));
        return Ok(Newton {
            z,
            residual: nr,
            steps,
            converged: ok,
        });
    }
    Ok(Newton {
        z,
        residual: res,
        steps,
        converged: done == 1,
    })
}

/// The step's length (Dynamics' `h:b_ack`): `z - a dz` for `a` = 1,
/// 1/2, 1/4 .. (at most 10 halvings), the first whose residual is
/// below `nr`; none when no such step lowers it.
fn back(
    f: &impl Fn(&[f64]) -> Result<Vec<f64>>,
    z: &[f64],
    dz: &[f64],
    nr: f64,
) -> Result<Option<Vec<f64>>> {
    let mut a = 1.0;
    for _ in 0..=10 {
        let z1: Vec<f64> = z.iter().zip(dz).map(|(x, d)| x - a * d).collect();
        let fz = f(&z1)?;
        let r1 = norm(&fz.iter().zip(&z1).map(|(p, q)| p - q).collect::<Vec<_>>());
        if r1 < nr {
            return Ok(Some(z1));
        }
        a *= 0.5;
    }
    Ok(None)
}

/// `dy:f_ixedPoints starts`: (the distinct fixed points in the order
/// found, how many starts reached each, how many converged).
pub fn fixed_points(
    f: &impl Fn(&[f64]) -> Result<Vec<f64>>,
    j: &impl Fn(&[f64]) -> Result<Vec<f64>>,
    s: &NewtonSettings,
    starts: &[Vec<f64>],
) -> Result<(Vec<Vec<f64>>, Vec<usize>, usize)> {
    let (mut pts, mut counts, mut conv) = (Vec::<Vec<f64>>::new(), Vec::new(), 0);
    for z0 in starts {
        let n = newton(f, j, s, z0)?;
        if !n.converged {
            continue;
        }
        conv += 1;
        let lim = s.merge * (1.0 + norm(&n.z));
        let near = pts
            .iter()
            .position(|p| norm(&p.iter().zip(&n.z).map(|(a, b)| a - b).collect::<Vec<_>>()) <= lim);
        match near {
            Some(i) => counts[i] += 1,
            None => {
                pts.push(n.z);
                counts.push(1);
            }
        }
    }
    Ok((pts, counts, conv))
}

/// `dy:s_ample (n, s)`, from 0: `(i n) / s`, or all of `0..n`.
pub fn sample(n: usize, s: usize) -> Vec<usize> {
    if n <= s {
        (0..n).collect()
    } else {
        (0..s).map(|i| i * n / s).collect()
    }
}

/// The median as the experiments take it: the mean of the two middle
/// values of the sorted list (the one middle value, twice, when odd).
pub fn median(v: &[f64]) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(f64::total_cmp);
    let n = s.len();
    0.5 * (s[(n - 1) / 2] + s[n / 2])
}

/// The nearest point's distance to the rows `xs` (`k` values each), over
/// their radius (the root mean square distance from their mean); -1
/// with no points.
pub fn nearest(pts: &[Vec<f64>], xs: &[f64], k: usize) -> f64 {
    if pts.is_empty() {
        return -1.0;
    }
    let n = xs.len() / k;
    let c: Vec<f64> = (0..k)
        .map(|j| (0..n).map(|i| xs[i * k + j]).sum::<f64>() / n as f64)
        .collect();
    let rad = ((0..n * k).map(|i| (xs[i] - c[i % k]).powi(2)).sum::<f64>() / n as f64).sqrt();
    let d = pts
        .iter()
        .map(|p| {
            (0..n)
                .map(|i| (0..k).map(|j| (xs[i * k + j] - p[j]).powi(2)).sum::<f64>())
                .fold(f64::INFINITY, f64::min)
                .sqrt()
        })
        .fold(f64::INFINITY, f64::min);
    d / rad
}

// ---------------------------------------------------------- a summary

/// One fixed point and what its Jacobian says.
#[derive(Clone, Debug, PartialEq)]
pub struct Point {
    pub z: Vec<f64>,
    /// How many starts reached it.
    pub count: usize,
    pub eigenvalues: Vec<Eigen>,
    pub kind: Kind,
    /// Its distance to the training states over their radius.
    pub distance: f64,
}

/// The dynamics of one representation's predictor.
#[derive(Clone, Debug, PartialEq)]
pub struct Geometry {
    /// The spectral radius of the Jacobian at each sampled test state.
    pub radii: Vec<f64>,
    /// The field against the steps taken, along the test trajectories:
    /// mean cosine, length ratio.
    pub cosine: f64,
    pub ratio: f64,
    /// Newton's starts and how many converged.
    pub starts: usize,
    pub converged: usize,
    pub points: Vec<Point>,
    /// The raw states' Jacobian against a known propagator at the
    /// sampled states, `|J - M| / |M|`, when one is given.
    pub propagator_gap: Option<Vec<f64>>,
}

/// How [`geometry`] samples and runs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GeometrySettings {
    /// Test states sampled, for the spectral radii and as Newton's starts.
    pub states: usize,
    pub newton: NewtonSettings,
}

impl GeometrySettings {
    /// experiments/gas/field.xtl's: 24 states, 50 steps, 1e-10, 1e-6.
    pub fn experiments(states: usize) -> GeometrySettings {
        GeometrySettings {
            states,
            newton: NewtonSettings {
                steps: 50,
                tol: 1e-10,
                merge: 1e-6,
            },
        }
    }
}

impl Geometry {
    /// The summary line's numbers, as the Tier A programs print them.
    pub fn counts(&self) -> (usize, usize, usize) {
        let c = |k: Kind| self.points.iter().filter(|p| p.kind == k).count();
        (c(Kind::Attracting), c(Kind::Saddle), c(Kind::Repelling))
    }

    pub fn nearest(&self) -> f64 {
        if self.points.is_empty() {
            -1.0
        } else {
            self.points
                .iter()
                .map(|p| p.distance)
                .fold(f64::INFINITY, f64::min)
        }
    }
}

/// The dynamics of predictor `p` on the test trajectories `te`, the
/// distances to the training trajectories `tr`'s states; `propagator`,
/// a known one-step matrix to hold the Jacobian against.
pub fn geometry(
    p: &Params,
    te: &Stack,
    tr: &Stack,
    s: &GeometrySettings,
    propagator: Option<&[f64]>,
    dev: &Device,
    dtype: DType,
) -> Result<Geometry> {
    geometry_of(
        p,
        std::slice::from_ref(te),
        &tr.data,
        s,
        propagator,
        dev,
        dtype,
    )
}

/// [`geometry`] on several sets of trajectories (stories of different
/// lengths; the states sampled over all their rows in order), the
/// distances to the rows `data`.
pub fn geometry_of(
    p: &Params,
    te: &[Stack],
    data: &[f64],
    s: &GeometrySettings,
    propagator: Option<&[f64]>,
    dev: &Device,
    dtype: DType,
) -> Result<Geometry> {
    let Some(k) = te.first().map(|r| r.k) else {
        bail!("no trajectories");
    };
    let f = |z: &[f64]| apply(p, z, k, dev, dtype);
    let j = |z: &[f64]| jacobian(p, z, dev, dtype);
    let all: Vec<f64> = te.iter().flat_map(|r| r.data.iter().copied()).collect();
    let st: Vec<Vec<f64>> = sample(all.len() / k, s.states)
        .into_iter()
        .map(|i| all[i * k..(i + 1) * k].to_vec())
        .collect();
    let mut radii = Vec::with_capacity(st.len());
    let mut gap = Vec::new();
    for z in &st {
        let jz = j(z)?;
        radii.push(spectral_radius(&jz, k)?);
        if let Some(m) = propagator {
            let d: Vec<f64> = jz.iter().zip(m).map(|(a, b)| a - b).collect();
            gap.push(norm(&d) / norm(m));
        }
    }
    let (cosine, ratio) = along_all(f, te)?;
    let (pts, counts, converged) = fixed_points(&f, &j, &s.newton, &st)?;
    let mut points = Vec::with_capacity(pts.len());
    for (z, count) in pts.into_iter().zip(counts) {
        let e = eigenvalues(&j(&z)?, k)?;
        let (kind, _) = classify(&e);
        let distance = nearest(std::slice::from_ref(&z), data, k);
        points.push(Point {
            z,
            count,
            eigenvalues: e,
            kind,
            distance,
        });
    }
    Ok(Geometry {
        radii,
        cosine,
        ratio,
        starts: st.len(),
        converged,
        points,
        propagator_gap: propagator.map(|_| gap),
    })
}

/// The one-step propagator of a chain of `m` unit masses and springs,
/// ends fixed, by a leapfrog step of `dt` (Systems' `c_hainStep`), as
/// the matrix `M` with `next = M state` (state: m displacements, then m
/// velocities), row-major.
pub fn chain_propagator(m: usize, dt: f64) -> Vec<f64> {
    let force = |x: &[f64]| -> Vec<f64> {
        (0..m)
            .map(|i| {
                let l = if i > 0 { x[i - 1] } else { 0.0 };
                let r = if i + 1 < m { x[i + 1] } else { 0.0 };
                l - 2.0 * x[i] + r
            })
            .collect()
    };
    let n = 2 * m;
    let mut out = vec![0.0; n * n];
    for c in 0..n {
        let e: Vec<f64> = (0..n).map(|i| if i == c { 1.0 } else { 0.0 }).collect();
        let (x, v) = e.split_at(m);
        let fx = force(x);
        let vh: Vec<f64> = (0..m).map(|i| v[i] + 0.5 * dt * fx[i]).collect();
        let x1: Vec<f64> = (0..m).map(|i| x[i] + dt * vh[i]).collect();
        let f1 = force(&x1);
        let v1: Vec<f64> = (0..m).map(|i| vh[i] + 0.5 * dt * f1[i]).collect();
        for (r, val) in x1.iter().chain(&v1).enumerate() {
            out[r * n + c] = *val;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn near(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-9
    }

    #[test]
    fn eigenvalues_known_by_hand() {
        let d = [0.5, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, -1.0];
        assert_eq!(
            eigenvalues(&d, 3).unwrap(),
            vec![(3.0, 0.0), (-1.0, 0.0), (0.5, 0.0)]
        );
        let (c, s) = (0.7f64.cos(), 0.7f64.sin());
        let rot = [0.8 * c, -0.8 * s, 0.8 * s, 0.8 * c];
        let e = eigenvalues(&rot, 2).unwrap();
        assert!(near(e[0].0, 0.8 * c) && near(e[0].1, 0.8 * s) && near(e[1].1, -0.8 * s));
        let comp = [
            2.0, 13.0, -38.0, 24.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0,
        ];
        let e = eigenvalues(&comp, 4).unwrap();
        for (got, want) in e.iter().zip([-4.0, 3.0, 2.0, 1.0]) {
            assert!(near(got.0, want) && near(got.1, 0.0), "{e:?}");
        }
        assert_eq!(eigenvalues(&[0.0; 9], 3).unwrap(), vec![(0.0, 0.0); 3]);
        assert!(eigenvalues(&[1.0; 6], 3).is_err());
    }

    #[test]
    fn eigenvalues_of_a_random_matrix_sum_to_its_trace() {
        let n = 20;
        let a: Vec<f64> = crate::xetal::uniform(n * n, 8)
            .unwrap()
            .iter()
            .map(|x| 2.0 * x - 1.0)
            .collect();
        let e = eigenvalues(&a, n).unwrap();
        let tr: f64 = (0..n).map(|i| a[i * n + i]).sum();
        let tr2: f64 = (0..n).map(|i| mul(&a, &a, n)[i * n + i]).sum();
        assert!(near(e.iter().map(|x| x.0).sum(), tr));
        assert!(near(e.iter().map(|x| x.1).sum(), 0.0));
        assert!(near(e.iter().map(|x| x.0 * x.0 - x.1 * x.1).sum(), tr2));
    }

    #[test]
    fn newton_finds_the_plane_s_three_fixed_points() {
        let f = |z: &[f64]| -> Result<Vec<f64>> {
            Ok(z.chunks(2)
                .flat_map(|r| [r[0] + 0.5 * (r[0] - r[0].powi(3)), 0.5 * r[1]])
                .collect())
        };
        let j = |z: &[f64]| -> Result<Vec<f64>> {
            Ok(vec![1.0 + 0.5 * (1.0 - 3.0 * z[0] * z[0]), 0.0, 0.0, 0.5])
        };
        let s = NewtonSettings {
            steps: 50,
            tol: 1e-12,
            merge: 1e-6,
        };
        let starts: Vec<Vec<f64>> = [
            [-2.0, 1.0],
            [-1.2, -0.5],
            [-0.4, 0.3],
            [0.05, 2.0],
            [0.6, -1.0],
            [1.3, 0.2],
            [2.0, -2.0],
        ]
        .iter()
        .map(|r| r.to_vec())
        .collect();
        let (pts, counts, conv) = fixed_points(&f, &j, &s, &starts).unwrap();
        let mut xs: Vec<f64> = pts.iter().map(|p| p[0]).collect();
        xs.sort_by(f64::total_cmp);
        assert_eq!(xs.len(), 3);
        for (x, w) in xs.iter().zip([-1.0, 0.0, 1.0]) {
            assert!(near(*x, w), "{xs:?}");
        }
        assert_eq!((conv, counts.iter().sum::<usize>()), (7, 7));
        let at = |x: f64| classify(&eigenvalues(&j(&[x, 0.0]).unwrap(), 2).unwrap());
        assert_eq!(at(0.0), (Kind::Saddle, 1));
        assert_eq!(at(1.0), (Kind::Attracting, 0));
        assert_eq!(classify(&[(1.5, 0.0), (-2.0, 0.0)]), (Kind::Repelling, 2));
        // No fixed point: on z + 1 + z^2 it gets stuck.
        let g = |z: &[f64]| -> Result<Vec<f64>> { Ok(z.iter().map(|x| x + 1.0 + x * x).collect()) };
        let gj = |z: &[f64]| -> Result<Vec<f64>> { Ok(vec![1.0 + 2.0 * z[0]]) };
        let n = newton(&g, &gj, &NewtonSettings { steps: 40, ..s }, &[0.5]).unwrap();
        assert!(!n.converged && n.steps < 40, "{n:?}");
    }

    #[test]
    fn sampling_and_the_median() {
        assert_eq!(sample(4, 10), vec![0, 1, 2, 3]);
        assert_eq!(sample(10, 3), vec![0, 3, 6]);
        assert_eq!(sample(10, 4), vec![0, 2, 5, 7]);
        assert_eq!(median(&[3.0, 1.0, 2.0]), 2.0);
        assert_eq!(median(&[4.0, 1.0, 2.0, 3.0]), 2.5);
    }

    #[test]
    fn the_chain_s_propagator_keeps_sizes_at_1() {
        let m = chain_propagator(4, 0.1);
        for e in eigenvalues(&m, 8).unwrap() {
            assert!((modulus(e) - 1.0).abs() < 1e-9, "{e:?}");
        }
    }
}
