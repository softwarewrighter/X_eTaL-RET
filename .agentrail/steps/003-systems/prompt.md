Saga 1 step 3 (toy-ret): systems. Host: either.

Library Systems (alias sy:, `just new-lib Systems sy: "synthetic systems with known macrovariables"`), plan R11. TDD with reg-rs baselines and pinned types.

- Particle gas: N particles in a unit box, state per particle (x, y, vx, vy); fixed time step; elastic wall reflections; no particle-particle collisions at first (say so), optionally a thermostat "heat input" that rescales speeds. Deterministic from a seed. Output a trajectory as a Float array [T, D] with D = 4N (the microstate), and a batch [N_traj, T, D] across seeds and heat schedules.
- Analytic macrovariables per time step: mean kinetic energy (temperature), total momentum, pressure from momentum transferred at the walls per step, density in a coarse grid.
- Coupled oscillators: a chain of M masses with springs (fixed ends), symplectic (leapfrog) integration; microstate positions and velocities; macrovariables: total energy and the energy in each normal mode (eigenvectors known analytically for the uniform chain), checked to be conserved within a stated tolerance.
- Tests: conservation, determinism under seed, shape validation errors (panic-*.xtl with .err baselines), the analytic normal modes against a direct computation.
- Keep sizes small enough for the interpreter (e.g. N <= 16 particles, M <= 8, T <= 64); record timing in the library page.
- Demos: micro versus macro (a few particles' raw state beside temperature and pressure; heating raises both).

File asks for anything X_eTaL or X_eTaL-tensors lacks. Library page, README catalog, CHANGES. Commit with .agentrail, complete, push.
