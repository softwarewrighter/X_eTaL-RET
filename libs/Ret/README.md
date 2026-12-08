# Ret

The RET model (Tier A): the paper's encoder at depth 0
(`z_t = LayerNorm(W h_t + b)`), an MLP encoder (a hidden layer
with GELU before it) and the paper's depth-1 attention encoder (a
causal transformer layer with rotary embeddings before it, equal to
Tier B's in f64), the residual-MLP predictor with the
exact GELU, the EMA teacher and the L1 prediction loss, checked
against an independent reference; every gradient derived by hand and
checked by finite differences; full-batch training as the reference
code trains.

```
"rt:" u_se< "Ret"
```

| Directory | What |
| --------- | ---- |
| [`src/`](src/) | the library, `Ret.xtl` |
| [`docs/`](docs/README.md) | the reference: every function, its type, examples, provenance |
| [`demos/`](demos/) | programs that use it |
| [`tests/`](tests/) | reg-rs baselines: the test programs, the pinned export types (`types.rgt`) and the demos (`demo-*.rgt`) |

```bash
just demo Ret          # run its demos
just run Ret           # run its test programs
just test-lib Ret      # check every baseline
```
