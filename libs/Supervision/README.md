# Supervision

Supervised RET: the paper's auxiliary head on the macrostate and its
loss (Eq. 5), their gradients, and training; checked against the
paper's own code and finite differences.

```
"su:" u_se< "Supervision"
```

| Directory | What |
| --------- | ---- |
| [`src/`](src/) | the library, `Supervision.xtl` |
| [`docs/`](docs/README.md) | the reference: every function, its type, examples, provenance |
| [`demos/`](demos/) | programs that use it |
| [`tests/`](tests/) | reg-rs baselines: the test programs, the pinned export types (`types.rgt`) and the demos (`demo-*.rgt`) |

```bash
just demo Supervision         # run its demos
just run Supervision          # run its test programs
just test-lib Supervision     # check every baseline
```
