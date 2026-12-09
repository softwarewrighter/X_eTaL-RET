# Dynamics

The dynamics a predictor defines: its field, fixed points by Newton's
method, nearby rollouts and returns, and the eigenvalues of a general
real matrix.

```
"dy:" u_se< "Dynamics"
```

| Directory | What |
| --------- | ---- |
| [`src/`](src/) | the library, `Dynamics.xtl` |
| [`docs/`](docs/README.md) | the reference: every function, its type, examples, provenance |
| [`demos/`](demos/) | programs that use it |
| [`tests/`](tests/) | reg-rs baselines: the test programs, the pinned export types (`types.rgt`) and the demos (`demo-*.rgt`) |

```bash
just demo Dynamics         # run its demos
just run Dynamics          # run its test programs
just test-lib Dynamics     # check every baseline
```
