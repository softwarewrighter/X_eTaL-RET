# Trace format

A **trace** is a recorded run: the hidden states a system or a model
produced, and whatever was computed from them (macrostates, targets,
labels, the model that made the macrostates), with metadata saying
exactly how. Capturing hidden states from a language model is the
expensive part of RET (the paper: 10 to 30 GPU-hours per backbone),
so it happens once, on the machine that has the model, and training,
analysis and the browser all read the files (plan R12, R13).

There are two forms of one logical content, and a browser form of a
native trace:

| Form | For | Arrays | Metadata |
| ---- | --- | ------ | -------- |
| text | X_eTaL (the Trace library), tests, fixtures, the browser's replay of small traces | one `NAME.txt` per array | `meta.txt` |
| native | the Rust tools: capture, GPU training, large traces | sharded safetensors | `meta.json`, `index.jsonl` |
| browser | the live explorer: one file the site fetches | one block of values | a JSON header |

The format's version is **1**. Readers reject a different major
version and ignore fields they do not know; adding an optional field
or array keeps the version, and removing or renaming one changes it.

## The logical content

A trace is a directory.

| Entry | Shape | Required | What |
| ----- | ----- | -------- | ---- |
| metadata | | yes | the fields below |
| `hidden` | `[N, T, D]`, or `[T_i, D]` per trajectory | yes | the microstate: hidden states of one layer (several layers: `hidden.L6`, `hidden.L11`, ...) |
| `macrostates` | `[N, T, K]` | no | an encoder's output for `hidden`, with that encoder in `model/` |
| targets | `[N, T, m]` | no | known macrovariables, named for what they are (`temperature`, `mode_energies`) |
| labels | `[N]` or `[N, T]` | no | behavioral outcomes (sycophantic or not, the program compiles or not) |
| `split_train`, `split_validation`, `split_test` | `[n]` | no | trajectory numbers (from 1), whole trajectories only (plan R10) |
| `training_log` | `[steps, 4]` | no | loss, learning rate, mean and smallest macrostate variance per step (`rt:t_rain`'s log) |
| `model/`, `teacher/` | | no | the encoder and predictor (and the EMA teacher) that made the macrostates, one array per parameter, named as the RET reference code's PyTorch `state_dict` names them |

Parameter names for Tier A's model (encoder depth 0, a two-layer
predictor), so that the same files load into the reference code and
into the Rust trainer:

| Name | Shape | Ret |
| ---- | ----- | --- |
| `encoder.output_proj.weight` | `[K, D]` | `W_e` |
| `encoder.output_proj.bias` | `[K]` | `b_e` |
| `encoder.output_norm.weight`, `.bias` | `[K]` | `g_e`, `c_e` |
| `predictor.net.0.weight`, `.bias` | `[H, K]`, `[H]` | `W_1`, `b_1` |
| `predictor.net.1.weight`, `.bias` | `[H]` | `g_1`, `c_1` (LayerNorm) |
| `predictor.net.3.block.0.weight`, `.bias` | `[H, H]`, `[H]` | `W_2`, `b_2` (the residual block's linear) |
| `predictor.net.3.block.1.weight`, `.bias` | `[H]` | `g_2`, `c_2` (its LayerNorm) |
| `predictor.net.4.weight`, `.bias` | `[K, H]`, `[K]` | `W_3`, `b_3` |

A deeper encoder adds the reference code's `encoder.layers.N.*` names.

### Metadata fields

| Field | Example | Required |
| ----- | ------- | -------- |
| `format` | `ret-trace-text 1`, `ret-trace-native 1` | yes |
| `producer` | the program and its version or commit | yes |
| `system` or `model` | `systems/gas`; `EleutherAI/pythia-160m` | yes |
| `revision` | the model's weight revision (a commit hash) | for models |
| `precision` | of the model run and of the stored arrays: `float16`, `bfloat16`, `float32`, `float64`; quantized runs say so (plan R14) | yes |
| `layer` | the hooked decoder block (the output of block 6 for Pythia-160M) | for models |
| `hidden_dim`, `trajectories`, `steps` | | yes |
| `dataset`, `prompts` | where the prompts came from, and their ids | for models |
| `sampling` | decoding: greedy (temperature 0, as the paper's closure analysis), or temperature, top-p and seed | for generated text |
| `seeds` | every seed that made the trace | yes |
| `split` | how the split files were made | when present |
| `encoder`, `z_dim`, `predictor_hidden`, `predictor_layers`, `train`, `init` | how `model/` was trained | when present |

## The text form

Each array is a file `NAME.txt`:

```
ret-trace-array 1
name hidden
shape 20 30 24
data
0.1765... 0.8021... (D numbers: one row of the last axis per line)
...
```

The numbers are written by X_eTaL's `f_ormat` and read by `n_umbers`,
which round-trip 64-bit floats exactly (the Trace tests check
awkward values such as 1e-300 and -2.5e17, and the fixtures' tens of
thousands of values come back bit for bit); arrays are Float. An empty
array keeps its shape. The metadata file is `key value` lines:

```
ret-trace-meta 1
format ret-trace-text 1
system systems/gas
...
```

The Trace library (`tr:`) reads and writes both, checking the magic
line, the header and the number count (errors of kind `format`). Text
is for traces of thousands of values, not billions.

## The native form

```
trace/
  meta.json                     the metadata fields above, as JSON
  index.jsonl                   one line per trajectory
  hidden-00000.safetensors      shards of about 1 GiB
  hidden-00001.safetensors
  macrostates-<sha8>-00000.safetensors   an encoder's output, <sha8> its checkpoint's
  model-<sha8>.safetensors      that checkpoint, state_dict names as above
  splits.json                   {"train": [...], "validation": [...], "test": [...]}
```

- **Tensors**: one per trajectory and layer, `traj.<id>.layer.<L>`, of
  shape `[T_i, D]` and the stored precision (`F16`, `BF16`, `F32`, or
  `F64` for exact traces such as Tier A's fixtures); `meta.json` says
  which (`dtype`).
  Trajectories keep their own lengths: no padding and no mask tensor;
  the length is the tensor's first axis.
- **index.jsonl** lines: `id`, `shard`, `tensor`, `length`, `prompt_id`,
  `prompt` (text), `token_ids`, `tokens` (text pieces), `generated_from`
  (the position where generation starts), `labels` (an object), `seed`.
- **Memory-mapped reading**: safetensors' header gives each tensor's
  offset, so a reader maps a shard and takes trajectories without
  reading the rest.
- A macrostate file names the checkpoint that made it (its SHA-256 in
  the file name and in its `__metadata__`), so macrostates are never
  separated from their encoder.

- **arrays.safetensors** holds every other array whole (targets,
  labels, the training log), under its name. Splits go to
  `splits.json`, macrostates to their own shards when a `model` is
  present.
- **The `format` key belongs to the form**: each form's writer adds its
  own (`ret-trace-text 1`, or `ret-trace-native 1` with `dtype`), and
  its reader checks and removes it, so converting between forms keeps
  the rest of the metadata unchanged.

## The Rust side

`crates/ret-trace` reads and writes both forms (`Trace::read_text`,
`write_text`; `native::read`, `native::write` with a dtype and a shard
size); the `ret` command converts and describes traces:

```bash
cargo run --release -p ret-cli -- trace info fixtures/gas
cargo run --release -p ret-cli -- trace to-native fixtures/gas work/gas-native --dtype f32
cargo run --release -p ret-cli -- trace to-text work/gas-native work/gas-text
```

Its tests check the fixtures' text-to-native-to-text round trip
exactly in f64 and within each precision otherwise (f32 1e-6, f16 1e-3,
bf16 8e-3 relative), shards, the model hash, damaged files, and,
against the pinned xetal itself, that X_eTaL reads every file Rust
rewrites from the fixtures as exactly the array X_eTaL wrote (a
deliberate 6-decimal rounding on the Rust side makes that test fail).
An in-memory `Trace` is rectangular, `[N, T, D]`. Traces of unequal
lengths, and traces too large for memory, are written and read one
trajectory at a time: `stream::ShardWriter` (as `ret capture` does) and
`stream::Reader` (memory-mapped). Their `index.jsonl` lines may also
carry `source`, `token_ids` and `boundaries` (where a planted scene
begins).

## The browser form

The live explorer fetches a trace as one file (`.rtb`), written by
`ret trace to-browser DIR FILE` from a native trace of one layer stored
in f16 or f32, and read the same way natively and in WebAssembly by
`crates/ret-pack`:

```
ret-trace-browser 1          the magic line
u32, little-endian           the header's length in bytes
the header (JSON)            meta (the native meta.json's pairs, in order, less format and dtype),
                             dtype (f16 or f32), dim, layer (the native tensors' layer name),
                             trajectories (each index line's id, length, source, token_ids,
                             boundaries, and tokens: each token's text)
the values                   each trajectory's [length, dim], row-major, little-endian, in dtype
```

`--tokenizer FILE` gives each token its text from a tokenizer.json
(byte-level BPE, as Pythia's); `--tokenizer auto` finds the trace's
model at its revision in the Hugging Face cache. A token is decoded
alone, as the tokenizer's own decode does it, so half of a multi-byte
character shows as U+FFFD. `ret trace from-browser FILE DIR` writes the
native trace back. The round trip gives back the same `meta.json`,
`index.jsonl` and shards, byte for byte. The tests check that in f16 and
f32, check damaged files, and check every token text of the 12
planted-scene stories against the Hugging Face decode behind the static
explorer. The explorer's traces are exported by `just site-traces`
into `site/data/traces/`.

X_eTaL reads the browser form too, with Trace's `tr:r_eadBrowser`
(libs/Trace/docs): the file read as Latin-1, a character per byte,
the values rebuilt from their bytes, the header read by key (dim, and
each trajectory's length, source and boundaries; not the tokens'
text). Demos 11 and 12 read the site's traces that way.

## In the explorer

The live explorer opens a trace of your own and saves its own, in the
page. No file is uploaded anywhere.

- **Opening.** Choose one `.rtb` file, or one array in text form
  (`hidden.txt` or `macrostates.txt`) with its `meta.txt` or without.
  The page reads the browser form with `crates/ret-pack`. X_eTaL's
  Trace library reads the text form, run by the site's engine
  (`web/ret-play`: `read_array`, `read_meta`). The file is put in the
  engine's in-memory store and `tr:r_ead` checks it there. The values
  come back as `f_ormat` prints them, so nothing changes on the way. An
  array of shape `[N, T, D]` gives N trajectories of T steps, and
  `[T, D]` gives one. The page holds values in f32, as the browser form
  does. It refuses a file and says why when it is not a trace file, is
  damaged, is a native trace's file (it names the conversion), has
  another rank, has a trajectory of fewer than two steps, or has a value
  that is not finite in f32. Text files over 16 MB are also refused:
  convert those to `.rtb`.
- **Converting a native trace.** Use `ret trace to-browser DIR
  FILE.rtb`, for one layer stored in f16 or f32. Alternatively, `ret
  trace to-text DIR OUT` writes the text form, which suits small traces.
- **Saving.** The shown trajectory saves as `hidden.txt` or
  `macrostates.txt` (`[T, D]`), written by the Trace library
  (`tr:w_rite`), and as its `meta.txt` (`tr:m_eta`). The metadata keeps
  the trace's own fields as `from_KEY` and says what was taken from
  where. It also carries `token_ids` and `boundaries`, which opening the
  file gives back to the trajectory. The shown set saves in the browser
  form. The tests check that a saved trajectory opens with the same
  values, and the smoke test opens one in headless Chrome (`?roundtrip`).
- **What it shows.** Every view replays the trace. Its PCA plane is
  fitted in the page on all its trajectories' unit rows
  (`ret_views::Basis::fit`). Fitted on the stories' rows, that function
  gives the published bases again (`crates/ret-views/tests/site.rs`).
  Phases are assigned when the trace has the published phases' width
  (128). Any two trajectories can be compared.

## Captured traces

`just prepare-data` (reference/python/prepare_data.py) tokenizes text
for capture as the reference code does (Pythia's tokenizer, no special
tokens; the Pile concatenated and cut into 512-token chunks) into
`work/data/<set>/tokens.jsonl`, with `data/manifests/<set>.json`
(source, license, counts, SHA-256). `just capture` writes
`work/traces/<set>` (Metal, f16) and `data/manifests/traces/<set>.json`
(the metadata and every file's size and SHA-256). The data and traces
stay in `work/`: the sources' licenses (the uncopyrighted Pile:
"other"; TinyStories: CDLA-Sharing-1.0; NuminaMath-CoT: Apache-2.0)
are recorded, and anything published later must respect them.

## How big traces get

One captured layer takes `S = N x T x D x B` bytes (N trajectories of T
tokens, D hidden dimensions, B bytes a value), before compression:

| Case | N | T | D | B | Size |
| ---- | - | - | - | - | ---- |
| the research's example | 10,000 | 512 | 4,096 | 2 (FP16) | 39.06 GiB |
| GPT-OSS-20B, layer 11 | 10,000 | 512 | 2,880 | 2 | 27.47 GiB |
| Pythia-160M, layer 6 | 10,000 | 512 | 768 | 2 | 7.32 GiB |
| the paper's Pythia training, cached | 3,000 steps x 64 chunks | 512 | 768 | 2 | 140.63 GiB (98,304,000 tokens) |
| this repository's gas fixture (text) | 20 | 30 | 24 | about 20 characters | 0.6 MB |

The last Pythia row is why the reference code extracts hidden states
inside its training loop instead of caching them. Saga 2 decides
between that and caching a subset (a few GiB fits every machine here).

## Fixtures

`fixtures/` holds the first experiment's synthetic traces in text form
(written by `fixtures/make.xtl`, `just fixtures`, deterministic):

| Directory | Arrays |
| --------- | ------ |
| `fixtures/gas/` | `hidden` [20, 30, 24], `macrostates` [20, 30, 8], `temperature`, `momentum`, `wall_impulse`, the three splits, `training_log`, `model/` and `teacher/` (RET trained as in experiments/gas/main.xtl), `init/` (the model before training), `grad/` (Tier A's `loss` and every parameter's gradient for `model/` and `teacher/` on the training trajectories), `steps3/` and `steps3_teacher/` (after 3 steps of the same configuration), `meta.txt` |
| `fixtures/chain/` | `hidden` [20, 40, 8], `macrostates` [20, 40, 4], `mode_energies`, the splits, `training_log`, `model/`, `teacher/`, `init/`, `grad/`, `steps3/`, `steps3_teacher/`, `meta.txt` |
| `fixtures/scores/gas/` | arrays alone, not a trace (`fixtures/scores.xtl`, `just fixtures-scores`): Tier A's unrounded `scores` [7, 8] of experiments/gas/main.xtl (a row per representation; closure, rollout 3, four probes, effective rank, total variance), the `density` it probes, and what each baseline fitted: `pca_mean`, `pca_components`, `projection`, `smooth_mean`, `smooth_components`, `ae_weight`, `ae_bias`, `ae_error`; `meta.txt` |
| `fixtures/mlp/gas/` | arrays alone, not a trace (`fixtures/mlp.xtl`, `just fixtures-mlp`): the MLP encoder on the gas of `fixtures/gas` (its hidden states and split): `init/` (`rt:i_nitMlp (24, 16, 8, 16)` seed 1), `grad/` (the loss and every gradient against the encoder of seed 2), `steps3/` and `steps3_teacher/`, `model/` and `teacher/` after 150 steps, `macrostates` and `training_log`; the hidden layer named `encoder.hidden.*` and `encoder.hidden_norm.*`; `meta.txt` |
| `fixtures/probes/` | arrays alone (`fixtures/probes.xtl`, `just fixtures-probes`): Tier A's probes with the ridge chosen on validation (`cl:p_robeChosen`, ridges 1e-6 to 100) on the gas of `fixtures/gas` and the chain of `fixtures/chain`, for the raw states, a random projection and the quadratic reference, each target: `chosen` [21, 3] (ridge, validation R^2, test R^2), `grid` [21, 5, 2] (each ridge's validation and test R^2), `chain_total` (the chain's total energy); `meta.txt` |

`fixtures/reference/` holds fixtures from the RET paper's own code
(reference/python, `just reference-fixtures`): `pythia/` (Pythia-160M's
layer-6 hidden states for two committed sentences, float32 and float16,
with token ids), `depth0/` and `depth1/` (a tiny reference encoder and
predictor in float64 with macrostates, loss and every gradient). See
reference/python/README.md.

The Trace library's `tests/fixtures.xtl` checks that they are current:
the hidden states equal a fresh simulation, the split is `cl:s_plit`'s,
and the stored model reproduces the stored macrostates exactly. They
are Saga 2's parity data: the Rust trainer must load `model/`, encode
`hidden` and match `macrostates`, and compute the loss and gradients
Tier A computes.
