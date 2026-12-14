# Systems

Synthetic microscopic systems with known macrovariables: a particle
gas (ideal, or of colliding disks), a chain of oscillators and a
rotator.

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
other (the gas of colliding disks below does): it is an ideal gas of non-interacting particles, so the speed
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

### The gas of colliding disks

The same gas with particle-particle collisions, so that energy moves
between particles and the velocity distribution relaxes. Each particle
is a disk of radius `r` and unit mass. Time is stepped, not
event-driven: after each move (and the walls), every pair whose
centers are closer than `2r` and that approaches collides elastically,
the pairs taken in order (by first index, then second). The two disks
exchange the components of their velocities along the line between
their centers and keep the rest.

Why this rule: it is the simplest one that conserves momentum and
kinetic energy exactly in every collision, whatever the step (equal
masses make the exchange exact). An event-driven simulation would get
the geometry exact too, but it needs the time of each next collision,
a sort of events and a variable step, much more code for the same
conservation. The price here is geometric: disks may overlap a little
at contact. A disk must move less than its radius in a step (checked),
so that two disks cannot pass through each other unseen. With the
heat input at 1.0, the total energy is constant to rounding (tested);
momentum is not, since the walls reflect.

At equilibrium the 2n velocity components are uniform on the sphere
of fixed energy, so the excess kurtosis of the components, a measure
of the distribution's shape, is exactly `-3 / (n + 1)` (`-6 / (f +
2)` for `f = 2n` components). It tends to 0, Maxwell-Boltzmann's
value, as n grows. Components drawn uniform, as `g_asInit` draws them,
start near -1.2; the ideal gas keeps that value forever, because the
walls only flip signs. Pressure is no longer `N T`: the disks' own
area raises it (measured below).

| Function | Type | What |
| -------- | ---- | ---- |
| `r sy:d_iskCollide state` | `Float -> Float -> (Float, Int)` | every touching, approaching pair collides in order: (the new state, the number of collisions); positions unchanged |
| `heat sy:d_iskStep (dt, r, state)` | `Float -> (Float, Float, Float) -> (Float, Float, Int)` | `g_asStep`, then `d_iskCollide`: (the new state, the wall impulse, the collisions) |
| `sy:d_iskRun (n, r, steps, dt, speed, heats, seed)` | `(Int, Float, Int, Float, Float, Float, Int) -> (Float, Float, Int)` | a trajectory from `g_asInit (n, speed, seed)`: (microstate as `g_asRun`'s, the wall impulse and the collisions of each step) |
| `sy:d_iskBatch (n, r, steps, dt, speed, heats, seeds)` | `(Int, Float, Int, Float, Float, Float, Int) -> (Float, Float, Int)` | one run per seed: (N by steps by 4n, N by steps, N by steps) |
| `sy:k_urtosis m` | `Float -> Float` | the excess kurtosis of the 2n velocity components at each step, about zero: `2n sum v^4 / (sum v^2)^2 - 3` |
| `sy:s_hellKurtosis n` | `Num a => a -> Float` | its equilibrium value for n disks with energy conserved, `-3 / (n + 1)` |

`temperature`, `m_omentum`, `p_ressure` and `d_ensity` apply to the
disk gas's microstate unchanged.

Measured (`experiments/disks/relax.xtl`, recorded in its baseline; 100
runs from the same starts as the ideal gas, steps of 0.02, radius
0.08):

| | 8 disks | 16 disks |
| - | ------- | -------- |
| the shell's kurtosis, `-3 / (n + 1)` | -0.333 | -0.176 |
| mean kurtosis, steps 151 to 300 | -0.428 +- 0.038 | -0.155 +- 0.030 |
| mean kurtosis, steps 501 to 1,500 (added after the row above) | -0.330 +- 0.023 | |
| the ideal gas, every step | -1.200 | -1.194 |
| relaxation, 1/e of the distance to the shell | step 21 (0.42 time units) | step 14 (0.28) |
| collisions per disk per unit time | 2.32 | 6.09 |
| collisions per disk by the relaxation | 0.98 | 1.70 |
| pressure over `N T` (the ideal gas) | 1.25 (1.00) | 1.64 (1.00) |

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
| `dt sy:c_hainStep s` | `Float -> Float -> Float` | one leapfrog step from the state row s (m displacements, then m velocities), as `c_hainRun` records it; linear, so the identity's rows stepped give the one-step propagator (tests/chainstep.xtl) |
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

## Seeds

The generator's first value is `16807 seed / (2^31 - 1)`: below 0.008
for every seed up to 1000, and nearly proportional to the seed. So runs
from small or neighboring seeds start alike in whatever the first
draws set: every rotator from seeds 1 to 40 starts with its first
coordinate near -1, and the first particle of every gas from seeds
1001 to 1020 (the first experiment's) starts with x between 0.0078 and
0.0080. Where that matters, draw the seeds from the generator itself,
`1 + f_loor 2147483640.0 * n sy:u_niform s`: `tests/seeds.xtl` shows a probe reading which way a
rotator turns from one state a few steps in at 0.94 from small seeds,
at chance (0.47) from drawn ones.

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
- The disk gas: a head-on collision swaps the velocities; receding or
  separated disks pass; a glancing collision at 45 degrees exchanges
  only the normal half; on 12 crowded disks every collision together
  keeps momentum and kinetic energy (to 1e-12) and leaves positions
  alone; a run's temperature constant without heat, and growing by
  `1.01^2` a step with it; the kurtosis by hand (components `1 -1 1 -1`
  give -2) and the shell's -1/3 for 8. Halving the exchange or
  colliding receding pairs instead fails these checks (tried).
- Batches equal to the runs of their seeds.
- Errors: a seed out of range, a step too long for the gas, heats of
  the wrong length, a chain of no masses, a disk of no radius, a step
  in which a disk moves its radius or more.

## Demos

- [`demos/gas-micro-macro.xtl`](../demos/gas-micro-macro.xtl): 64
  numbers a step beside temperature, pressure, momentum and density;
  heating raises temperature and pressure together, and mean pressure
  follows `N T` (within 4% to 6% over one time unit of 16 particles: a
  small sample's noise).
- [`demos/gas-collisions.xtl`](../demos/gas-collisions.xtl): twenty
  runs of 8 particles with and without collisions from the same
  starts: temperature the same, the ideal gas's velocity kurtosis
  fixed at its start, the disks' falling toward the shell's -1/3.
- [`demos/chain-modes.xtl`](../demos/chain-modes.xtl): the
  displacements change all the time; the energy in each mode does not.

## Speed

At these sizes the interpreter is no obstacle: the seven test programs
(up to 16 particles and 6 masses; the disk tests about 100 steps of 8
disks) run in about 1.7 seconds together on an Apple M1 Ultra, the
disk tests in 0.2 s. A run of 8 disks for 200 steps takes about 0.2 s;
`experiments/disks/relax.xtl` (500 runs of 300 to 1,500 steps) takes
about a minute.

## Provenance

Written for X_eTaL-RET. The generator is Park and Miller, "Random
number generators: good ones are hard to find", Communications of the
ACM 31(10), 1988. The disk collision is the textbook elastic collision of equal
masses, and the energy shell's kurtosis follows from the moments of the
uniform distribution on a sphere. The chain's normal modes are the standard result for
a uniform chain with fixed ends (any classical mechanics text, e.g.
Goldstein, Classical Mechanics, chapter 6). The ideal-gas pressure is
the kinetic theory of a gas in a box.
