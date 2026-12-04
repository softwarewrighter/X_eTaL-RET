# Trace

Trace files in text form: arrays with a name and a shape, metadata as
key-value lines.

```
"tr:" u_se< "Trace"
```

Put each library's `src/` directory on `XETAL_PATH` (`just path`
prints them; see the [README](../../../README.md)); `tr:` is the
recommended alias. Trace imports Strings (from X_eTaL-libraries).

A trace is a recorded run: hidden states, macrostates, targets and the
model that made them, with metadata. `docs/trace-format.md` at the
repository's root defines it in two forms; this library is the text
form, which X_eTaL, the tests, the fixtures and the browser share with
the native tools. Numbers are written by `f_ormat` and read by
`n_umbers`, which round-trip 64-bit floats exactly; arrays are Float.
The live explorer reads and writes trace files with it in the page,
run by the site's engine (`web/ret-play`; docs/trace-format.md, "In
the explorer").

## Functions

| Function | Type | What |
| -------- | ---- | ---- |
| `tr:t_ext (name, a)` | `Num a => (Char, a) -> Char` | an array's text form: `ret-trace-array 1`, `name`, `shape`, `data`, then a row of the last axis per line |
| `tr:p_arse t` | `Char -> (Char, Float)` | (name, array) from that text; a wrong first line, a missing header line or a count of numbers that is not the shape's product is an error of kind `format`, saying which |
| `(name, a) tr:w_rite path` | `Num a => (Char, a) -> Char -> Int` | the text written to a file (made with its directories); the characters written |
| `tr:r_ead path` | `Char -> (Char, Float)` | `p_arse` of a file |
| `dir tr:w_riteAll (names, arrays)` | `Char -> (Box Char, Box a) -> Int` | each boxed array to `dir/NAME.txt` |
| `dir tr:r_eadAll names` | `Char -> Box Char -> Box Float` | the arrays back, each file's name checked |
| `tr:m_eta lines` | `Box Char -> Char` | metadata text from `key value` lines (a strand of string literals) |
| `key tr:m_etaGet m` | `Char -> Char -> Char` | the value of the first line starting with key; no such key is an error of kind `format` |

## Examples

From `../tests/examples.xtl`:

```
      "seed" tr:m_etaGet tr:m_eta "system systems/gas" "seed 1"
1
```

An array's text form, and back:

```
      tr:t_ext ("v", 2 2 r_eshape 1.5 -2.0 0.25 4.0)
ret-trace-array 1
name v
shape 2 2
data
 1.5 -2.0
0.25  4.0
```

## What the tests check

- Round trips of a rank-3 array, awkward values (0.1, 1e-300, -2.5e17,
  0.000001234), a single value and an empty array that keeps its
  shape; the header; metadata by key.
- Errors: not a trace array, a wrong count of numbers, a missing key.
- **The fixtures** (`tests/fixtures.xtl`): `fixtures/gas` and
  `fixtures/chain` hold the simulation's hidden states exactly, the
  split `cl:s_plit` makes, and a model that reproduces the stored
  macrostates exactly.

## Demos

- [`demos/round-trip.xtl`](../demos/round-trip.xtl): a gas trajectory
  written to `work/` and read back, unchanged.

## Provenance

Written for X_eTaL-RET. X_eTaL's own data notation (xtln, its Saga 37)
is planned but not built at the pinned commit; this plain text form
stands in for it and would move to xtln when it lands.
