# Trace

Trace files in text form: arrays with a name and a shape, metadata as
key-value lines; and a reader for the browser form, the binary file
the site publishes.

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
| `tr:p_arseBrowser t` | `Char -> (Int, Int, Box Int, Box Char, Box Float)` | a trace in the browser form, given as Latin-1 text (a character per byte): (dim, the trajectories' lengths, each one's planted-scene boundaries, from 0, empty when none, each one's source, each one's `[length, dim]` values); f16 and f32 decoded exactly, subnormals included; anything else is an error of kind `format` |
| `tr:r_eadBrowser path` | `Char -> (Int, Int, Box Int, Box Char, Box Float)` | `p_arseBrowser` of a file, read with `[]N_GETE (path, "latin-1")` |
| `tr:r_eadPhases path` | `Char -> (Float, Float, Int)` | the phase fit the site publishes beside the traces (`site/data/phases`, written by `ret phases fit`; docs/phases.md): (the training mean, K values; the cluster centers, C by K; each cluster's group, from 0); read by key as the browser header is; the tree and metadata are not read |

## The browser form

The site's traces (`site/data/traces/*.rtb`, written by `ret trace
to-browser`) are binary: a magic line, a little-endian u32 header
length, a JSON header, then the values as little-endian f16 or f32.
X_eTaL has no byte type; reading the file as Latin-1 gives one
character per byte, and `[]U_CS` turns them into the numbers 0 to
255, from which the values are rebuilt by arithmetic. There is no JSON
parser either: the header is read by key. Its writer puts every key
after a comma or an opening brace, and inside a JSON string a quote is
always escaped, so `,"key":` occurs only as a key (the search narrows
the places of the pattern's first character, since Strings' `f_ind`,
which tabulates every position, took 12 seconds on the 105 KB phase
fit); the reader takes
`dtype`, `dim`, and each entry's `length`, `source` and `boundaries`.
The tokens' text and the metadata are not read. A source holding a
JSON escape is refused rather than read wrongly; an f16 or f32
infinity or NaN is an error.

```
      (d, ls, bs, ss, zs) := tr:r_eadBrowser "site/data/traces/planted-scenes.rtb"
      d
768
      ls
108 107 102 98 111 104
```

In the browser (the demo pages' Run button), `r_eadBrowser` reads the
file from the engine's store, where the page puts the bytes it fetched.
X_eTaL's memory store keeps only text, so the site's engine
(web/ret-play) installs a store of its own that also keeps bytes as they
are (docs/xetal-asks.md X2).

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
- Errors: not a trace array, a wrong count of numbers, a missing key,
  not a browser trace.
- **The browser form** (`tests/browser.xtl`): packs built byte by byte
  in f16 (1, -2, 0.5, the smallest subnormal, the largest value, 0)
  and f32 (1, -0.15625, the smallest subnormal), with keys quoted
  inside a token's text that must not be read as keys; then the site's
  planted-scene traces (Pythia-160M's hidden states, f16, and RET's
  macrostates of them, f32) against Python's `struct` reading: the
  lengths, boundaries and sources, the first values exactly, whole
  trajectories' sums within Check's tolerance. Two mutations (the f16
  exponent bias, the f32 implicit bit) were caught.
- **The phase fit** (`tests/phases.xtl`): the site's fit's mean,
  centers and groups against Python's `json` reading.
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
