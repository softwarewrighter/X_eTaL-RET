# Systems

Synthetic microscopic systems with known macrovariables: a particle
gas and a chain of oscillators.

```
"sy:" u_se< "Systems"
```

Put each library's `src/` directory on `XETAL_PATH` (`just path`
prints them; see the [README](../../../README.md)); `sy:` is the
recommended alias.

An effective theory describes a system with a few variables instead of
its every part: a gas by its temperature and pressure, not by each
molecule. Before a learned effective theory (RET) is trusted on a
language model, it should rediscover macrovariables that are known.
This library makes such systems. Each is simulated deterministically
from a seed; its trajectory is the *microstate*, a Float matrix with
one row per time step (`T` by `D`), and batches stack trajectories
into a rank-3 array (`N` by `T` by `D`). Beside each system are its
macrovariables, computed exactly from the microstate: the answers to
look for.

## Functions

### Random numbers

| Function | Type | What |
| -------- | ---- | ---- |
| `n sy:u_niform seed` | `Int -> Int -> Float` | n values in (0, 1) from Park and Miller's minimal standard generator (`s <- 16807 s mod (2^31 - 1)`, each value `s / (2^31 - 1)`), started at seed (1 to 2147483646) |

The generator is pure: a seed gives the same values in every program,
whatever seed the program itself runs with. From seed 1 it gives the
published sequence 16807, 282475249, 1622650073, ... (divided by
`2^31 - 1`), which the tests check.

### The particle gas

`n` particles in the unit box, each a row `x y vx vy`, unit mass,
reflected elastically by the walls. Particles do not collide with each
other: it is an ideal gas of non-interacting particles, so the speed
distribution never relaxes to Maxwell's, but temperature, pressure and
density are well defined. Temperature is the mean kinetic energy per
particle (two degrees of freedom, `k = 1`), so the ideal-gas law for
the box's area of 1 reads `P = N T`. A heat input multiplies every
velocity by a factor at the start of a step (1.0 for none), as a
thermostat would.

| Function | Type | What |
| -------- | ---- | ---- |
| `sy:g_asInit (n, speed, seed)` | `(Int, Float, Int) -> Float` | n particles at uniform positions, velocity components uniform in (-speed, speed): an n by 4 matrix |
| `heat sy:g_asStep (dt, state)` | `Float -> (Float, Float) -> (Float, Float)` | one step: velocities times heat, a move of dt, reflections; gives (the new state, the momentum the walls received). A particle may move less than half the box in a step |
| `sy:g_asRun (n, steps, dt, speed, heats, seed)` | `(Int, Int, Float, Float, Float, Int) -> (Float, Float)` | a trajectory with one heat input per step: (microstate, steps by 4n, each row the state after that step as `x y vx vy` per particle; the wall impulse of each step) |
| `sy:g_asBatch (n, steps, dt, speed, heats, seeds)` | `(Int, Int, Float, Float, Float, Int) -> (Float, Float)` | one run per seed, heats a row per trajectory (or one row for all): (N by steps by 4n, N by steps) |
| `sy:t_emperature m` | `Float -> Float` | the temperature at each step, the mean of `(vx^2 + vy^2) / 2` |
| `sy:m_omentum m` | `Float -> Float` | the total momentum at each step, T by 2 |
| `dt sy:p_ressure impulses` | `Float -> Float -> Float` | each step's wall impulse over the walls' length (4) and dt; its mean over a long run is `N T` |
| `g sy:d_ensity m` | `Int -> Float -> Float` | the fraction of particles in each cell of a g by g grid at each step, T by g^2 (cells along x first) |

### The chain of oscillators

`m` unit masses joined by unit springs, both ends fixed at 0. Mass `i`
feels the force `x_(i-1) - 2 x_i + x_(i+1)`. The normal modes are
known exactly: mode `k` has shape `sqrt(2 / (m + 1)) sin(k i pi / (m + 1))`
over the masses and frequency `2 sin(k pi / (2 (m + 1)))`, and the
energy of each mode is conserved on its own. Steps are leapfrog
(velocity Verlet), which is symplectic: the energy stays near its
start instead of drifting. The microstate is the displacements, then
the velocities, `2m` values a step.

| Function | Type | What |
| -------- | ---- | ---- |
| `sy:c_hainForce x` | `Float -> Float` | the force on each mass for displacements x |
| `sy:m_odes m` | `Int -> (Float, Float)` | (mode shapes, m by m with mode k in row k, orthonormal; frequencies, lowest first) |
| `sy:c_hainInit (m, amp, seed)` | `(Int, Float, Int) -> (Float, Float)` | displacements and velocities uniform in (-amp, amp), as (x, v) |
| `sy:c_hainRun (m, steps, dt, amp, seed)` | `(Int, Int, Float, Float, Int) -> Float` | a trajectory, steps by 2m; dt must be below 1 (leapfrog is unstable beyond) |
| `sy:c_hainBatch (m, steps, dt, amps, seeds)` | `(Int, Int, Float, Float, Int) -> Float` | one run per seed, an amplitude per trajectory (or one for all): N by steps by 2m |
| `sy:c_hainEnergy ms` | `Float -> Float` | the total energy at each step |
| `sy:m_odeEnergies ms` | `Float -> Float` | the energy in each mode at each step, T by m; the rows sum to the total |

### The rotator

The simplest system with a known effective theory: a hidden point in
the plane turning by a fixed angle each step, `z_(t+1) = R z_t`, a
linear and closed macro-dynamics, seen through a fixed embedding into
`d` dimensions (row `i` is `(cos i, sin 2i)`) plus uniform noise. A
good macrostate recovers the plane, up to a linear map, and predicts
its next value from its current one alone.

| Function | Type | What |
| -------- | ---- | ---- |
| `sy:r_otatorEmbedding d` | `Int -> Float` | the fixed embedding, d by 2 |
| `sy:r_otatorRun (d, steps, angle, noise, seed)` | `(Int, Int, Float, Float, Int) -> (Float, Float)` | (microstate, steps by d; the hidden points, steps by 2), the start uniform in `(-1, 1)^2` |
| `sy:r_otatorBatch (d, steps, angle, noise, seeds)` | `(Int, Int, Float, Float, Int) -> (Float, Float)` | one run per seed: (N by steps by d, N by steps by 2) |

## Examples

From `../tests/examples.xtl`:

```
      3 sy:u_niform 1
0.000007826369259425611 0.13153778814316625 0.7556053221950332
      sy:c_hainForce 0.0 1.0 1.0
1.0 -1.0 -1.0
```

The three normal-mode frequencies of a chain of three masses,
`2 sin(k pi / 8)`:

```
      (_, w) := sy:m_odes 3
      w
0.7653668647301796 1.414213562373095 1.8477590650225735
```

A gas of 16 particles for 200 steps is a 200 by 64 microstate:

```
      (m, j) := sy:g_asRun (16, 200, 0.01, 1.0, 200 r_eshape 1.0, 11)
      s_hape m
200 64
```

## What the tests check

- The generator's first values from seed 1 against the published
  sequence; determinism; the mean of 10,000 values within 0.01 of 0.5.
- The gas: a step by hand (free flight, reflections in x and y, the
  wall impulse `2 |v|` per hit, heat input); determinism; kinetic
  energy constant without heat (to 1e-12); temperature growing by
  exactly `1.01^2` a step when heated by 1.01; density fractions
  summing to 1; the ideal-gas law, mean pressure against `N T`, within
  10% over 400 steps of 16 particles (measured: 5.98 against 6.06).
- The chain: forces by hand; the modes orthonormal and eigenvectors of
  the force (the force on mode `k` is `-w_k^2` times it), checked
  against the force function directly; the frequencies; the total
  energy and each mode's energy constant within 0.1% of the total over
  200 steps of 0.02 (measured: 0.024% and 0.017%; at a step of 0.05
  they are 0.15% and 0.10%, which the test would reject); the mode
  energies summing to the total.
- The rotator: each step turns the hidden point by the angle (checked
  against the rotation matrix), the radius is kept, without noise the
  microstate is exactly `E z`, the noise stays in its bound.
- Batches equal to the runs of their seeds.
- Errors: a seed out of range, a step too long for the gas, heats of
  the wrong length, a chain of no masses.

## Demos

- [`demos/gas-micro-macro.xtl`](../demos/gas-micro-macro.xtl): 64
  numbers a step beside temperature, pressure, momentum and density;
  heating raises temperature and pressure together, and mean pressure
  follows `N T` (within 4% to 6% over one time unit of 16 particles: a
  small sample's noise).
- [`demos/chain-modes.xtl`](../demos/chain-modes.xtl): the
  displacements change all the time; the energy in each mode does not.

## Speed

At these sizes the interpreter is no obstacle: the four test programs
(about 1,000 simulated steps in all, up to 16 particles and 6 masses)
run in about 1.3 seconds together on an Apple M1 Ultra.

## Provenance

Written for X_eTaL-RET. The generator is Park and Miller, "Random
number generators: good ones are hard to find", Communications of the
ACM 31(10), 1988. The chain's normal modes are the standard result for
a uniform chain with fixed ends (any classical mechanics text, e.g.
Goldstein, Classical Mechanics, chapter 6). The ideal-gas pressure is
the kinetic theory of a gas in a box.
