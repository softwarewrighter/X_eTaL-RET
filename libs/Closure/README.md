# Closure

Measuring a representation as the RET paper does: closure (a fresh
predictor's held-out R^2), rollout, variance, effective rank, collapse,
splits by whole trajectory and linear probes (their ridge fixed, or
chosen on validation trajectories).

```
"cl:" u_se< "Closure"
```

| Directory | What |
| --------- | ---- |
| [`src/`](src/) | the library, `Closure.xtl` |
| [`docs/`](docs/README.md) | the reference: every function, its type, examples, provenance |
| [`demos/`](demos/) | programs that use it |
| [`tests/`](tests/) | reg-rs baselines: the test programs, the pinned export types (`types.rgt`) and the demos (`demo-*.rgt`) |

```bash
just demo Closure         # run its demos
just run Closure          # run its test programs
just test-lib Closure     # check every baseline
```
