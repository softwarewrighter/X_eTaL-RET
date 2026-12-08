# Trace

Trace files in text form (docs/trace-format.md): arrays with a name
and a shape, metadata as key-value lines; exact round trips; the
fixtures checked. It also reads the browser form, the binary traces
the site publishes (`tr:r_eadBrowser`).

```
"tr:" u_se< "Trace"
```

| Directory | What |
| --------- | ---- |
| [`src/`](src/) | the library, `Trace.xtl` |
| [`docs/`](docs/README.md) | the reference: every function, its type, examples, provenance |
| [`demos/`](demos/) | programs that use it |
| [`tests/`](tests/) | reg-rs baselines: the test programs, the pinned export types (`types.rgt`) and the demos (`demo-*.rgt`) |

```bash
just demo Trace         # run its demos
just run Trace          # run its test programs
just test-lib Trace     # check every baseline
```
