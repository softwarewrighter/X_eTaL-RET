# Baselines

The representations RET must beat, fitted on training trajectories
and scored the same way: raw states, random projection, PCA, causal
averaging and a linear autoencoder.

```
"bl:" u_se< "Baselines"
```

| Directory | What |
| --------- | ---- |
| [`src/`](src/) | the library, `Baselines.xtl` |
| [`docs/`](docs/README.md) | the reference: every function, its type, examples, provenance |
| [`demos/`](demos/) | programs that use it |
| [`tests/`](tests/) | reg-rs baselines: the test programs, the pinned export types (`types.rgt`) and the demos (`demo-*.rgt`) |

```bash
just demo Baselines         # run its demos
just run Baselines          # run its test programs
just test-lib Baselines     # check every baseline
```
