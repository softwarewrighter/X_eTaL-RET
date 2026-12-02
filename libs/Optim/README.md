# Optim

Optimization over a flat parameter vector: finite differences, SGD,
AdamW, global-norm clipping, warmup and cosine schedules, the EMA
teacher's momentum, each checked against PyTorch's documented
formulas.

```
"op:" u_se< "Optim"
```

| Directory | What |
| --------- | ---- |
| [`src/`](src/) | the library, `Optim.xtl` |
| [`docs/`](docs/README.md) | the reference: every function, its type, examples, provenance |
| [`demos/`](demos/) | programs that use it |
| [`tests/`](tests/) | reg-rs baselines: the test programs, the pinned export types (`types.rgt`) and the demos (`demo-*.rgt`) |

```bash
just demo Optim         # run its demos
just run Optim          # run its test programs
just test-lib Optim     # check every baseline
```
