# Classify

Binary probes and their score: the difference of means, logistic
regression and balanced accuracy, as the RET reference code's, checked
against it.

```
"cf:" u_se< "Classify"
```

| Directory | What |
| --------- | ---- |
| [`src/`](src/) | the library, `Classify.xtl` |
| [`docs/`](docs/README.md) | the reference: every function, its type, examples, provenance |
| [`demos/`](demos/) | programs that use it |
| [`tests/`](tests/) | reg-rs baselines: the test programs, the pinned export types (`types.rgt`) and the demos (`demo-*.rgt`) |

```bash
just demo Classify         # run its demos
just run Classify          # run its test programs
just test-lib Classify     # check every baseline
```
