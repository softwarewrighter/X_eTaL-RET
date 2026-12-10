# Dimension

The dimension a cloud of states uses: the participation ratio and
TwoNN.

```
"dm:" u_se< "Dimension"
```

| Directory | What |
| --------- | ---- |
| [`src/`](src/) | the library, `Dimension.xtl` |
| [`docs/`](docs/README.md) | the reference: every function, its type, examples, provenance |
| [`demos/`](demos/) | programs that use it |
| [`tests/`](tests/) | reg-rs baselines: the test programs, the pinned export types (`types.rgt`) and the demos (`demo-*.rgt`) |

```bash
just demo Dimension         # run its demos
just run Dimension          # run its test programs
just test-lib Dimension     # check every baseline
```
