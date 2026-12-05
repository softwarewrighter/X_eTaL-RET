# Systems

Synthetic microscopic systems with known macrovariables: a particle
gas (temperature, pressure, momentum, density), ideal or of colliding
disks (whose velocity distribution relaxes), a chain of
oscillators (total and normal-mode energies) and a rotator (a hidden
point turning in the plane), each deterministic from
a seed, as the ground truth an effective theory should rediscover.

```
"sy:" u_se< "Systems"
```

| Directory | What |
| --------- | ---- |
| [`src/`](src/) | the library, `Systems.xtl` |
| [`docs/`](docs/README.md) | the reference: every function, its type, examples, provenance |
| [`demos/`](demos/) | programs that use it |
| [`tests/`](tests/) | reg-rs baselines: the test programs, the pinned export types (`types.rgt`) and the demos (`demo-*.rgt`) |

```bash
just demo Systems          # run its demos
just run Systems           # run its test programs
just test-lib Systems      # check every baseline
```
