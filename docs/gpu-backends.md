# GPU backends

How Tier B computes: the tensor backend, the devices, and what was
measured. Every number here comes from `just capabilities` (the tests
in `crates/ret-backend/tests/capabilities.rs`, run with `--nocapture`)
on the machine named, unless it says otherwise.

## The choice: Candle

**Candle 0.11.1** (`candle-core`), with its `metal` feature on Apple
silicon. Chosen on 2026-12-01 against the three things Tier B must do:

| Requirement | Evidence | Result |
| ----------- | -------- | ------ |
| Run on the Apple GPU | `metal_matmul_agrees_and_is_timed`: a 1024 by 1024 by 1024 f32 product on the Metal device (checked to be the device the result lives on) | 0.5 ms (about 4,700 GFLOP/s) against 2.5 to 3.1 ms on the CPU (690 to 860 GFLOP/s); the same values as the CPU, both 7.7e-5 from an f64 product |
| Differentiate Tier A's model | `cpu_f64_autodiff_matches_finite_differences`: Candle's backward of Tier A's loss (linear, LayerNorm, exact GELU from `erf`, the residual block, mean absolute error, the teacher detached), D 3, K 3, H 4 | all 85 parameter gradients within 7.3e-8 of central finite differences (by `max \|g - fd\| / max(1e-3, \|g\| + \|fd\|)`), on the CPU in f64 (4.7e-6 with Candle's `gelu_erf`: see below) |
| The same on the GPU | `metal_f32_autodiff_is_close_to_cpu_f64` | Metal in f32 within 2.3e-5 of the CPU's f64 gradients |
| Run Pythia-160M with access to block 6's output | `candle-transformers` 0.11.1 has no GPT-NeoX model (it has Llama, Mistral, Phi, StableLM, Qwen and others) | a GPT-NeoX forward of our own on Candle tensors (Saga 2 step 5); Pythia-160M's weights are published as `model.safetensors` (375 MB), which Candle reads |

Burn was the fallback and was not tried: Candle met every requirement,
and its missing GPT-NeoX is a small architecture to write (below).

## What the evidence also showed

- **No f64 on Metal.** `metal_has_no_f64`: "Metal contiguous unary
  usqr F64 not implemented". So parity with Tier A (plan R6: 1e-9) is a
  CPU job in f64; the GPU runs f32 (or f16, bf16) with tolerances
  measured against it. Tensors are moved to the CPU before converting
  to f64.
- **LayerNorm's eps.** candle-nn's `layer_norm_slow` takes eps as an
  f32, and 1e-5 as an f32 is 9.9999997e-6, not Tier A's 1e-5. Tier B
  has its own LayerNorm with eps exactly 1e-5 (a few composed ops,
  differentiable on every device); candle-nn's fused `layer_norm` and
  `rope` kernels are for inference only, where their speed matters and
  gradients do not.
- **The fused kernels have no gradients**: in candle-nn 0.11.1's source
  only the sigmoid op defines a backward; the fused `layer_norm`,
  `rms_norm`, softmax and `rope` ops do not. Training uses composed
  operations (LayerNorm written out, rotary embeddings from `rope`'s
  slow form), which autodiff handles.

## The paper's encoder

`crates/ret-model` runs the encoder at any depth: pre-norm causal
transformer layers at the hidden width (LayerNorm, attention, residual;
LayerNorm, a 4x MLP with the exact GELU, residual), then the projection
to the macrostate and its LayerNorm, parameters named as the
reference's state_dict. Its attention follows the reference's, which
differs from Pythia's: one unbiased QKV projection split into three
blocks of the width (not interleaved per head), rotary embeddings over
each head's whole dimension, inverse frequencies and positions in f32
(the reference's float buffer) before the model's dtype, an unbiased
output projection. The softmax subtracts a detached row maximum, which
changes nothing in exact arithmetic. Depth 0 is Tier A's model.

## Found while matching Tier A

- **Candle's `gelu_erf` backward is about 1e-6 off.** Its derivative
  uses 0.398942 for 1/sqrt(2 pi) (0.3989422804...): forward values are
  exact, gradients are not (Tier B's gradients differed from Tier A's by
  1.75e-6 with it). Tier B composes the exact GELU from `erf`, whose
  backward uses the exact constant; the gradients then agree to 4e-15.
  A defect worth reporting to Candle (not reported from here: the
  user's call).
- **`abs`'s backward at exactly 0 is +1** in Candle (Tier A and PyTorch
  use 0). It matters only for a residual that is exactly 0, which real
  data does not produce; recorded, not worked around.
- **Convert to f64 on the CPU.** Metal has no f64 conversion either, so
  every value bound for a log is moved to the CPU before `to_dtype`.

## GPT-NeoX for Pythia-160M

From the model's `config.json` (`EleutherAI/pythia-160m`): 12 layers, 12
heads, hidden size 768, intermediate 3072, exact GELU (`"gelu"`),
LayerNorm eps 1e-5, rotary embeddings on 25% of each head's 64
dimensions (16) with base 10000, `use_parallel_residual: true`
(`x + attention(LN1(x)) + MLP(LN2(x))`), untied input and output
embeddings, vocabulary 50,304, weights stored as float16. The paper
hooks the output of block 6 (`layer_index: 6` in its config, a forward
hook on `layers[6]`). The reference environment settled which entry
that is: the hook's output equals transformers'
`output_hidden_states[7]` exactly (entry 0 being the embeddings), the
residual stream after the seventh decoder block, index 6
(fixtures/reference/pythia). Loading the model in float16, as the
paper's configuration does, moves those hidden states by up to 6.1e-4
of their largest magnitude.

## Capture: Pythia-160M on Candle

`crates/ret-capture` is a GPT-NeoX forward of our own (Candle has
none), following transformers' modeling_gpt_neox: the fused QKV laid
out per head (`[heads, 3 x 64]`, then split), rotary embeddings on the
first 16 of each head's 64 dimensions in rotate-half form (cos and sin
computed in f32), the parallel residual, the exact GELU, LayerNorm in
f32. It loads only the blocks up to the hook and stops there.

| Check (`crates/ret-capture/tests/pythia.rs`, against fixtures/reference/pythia) | Measured |
| ------------------------------------------------------------------------------- | -------- |
| CPU f32 against the reference extractor in f32 | 1.9e-6 of the largest magnitude |
| Metal f32 | 1.7e-6 |
| Metal f16 against the reference in f16 | 4.3e-4 (the reference's own f16-to-f32 gap is 6.1e-4) |
| CPU f16 | 1.1e-2: Candle's CPU product in f16 loses precision; capture in f16 on Metal, or in f32 |
| Blocks 5 and 7 | both differ from the hook by more than 1%: the hook is block 6 |

**f16 overflow.** In f16, `q k^T` overflows (above 65,504) in block 5 for
ordinary text under Candle's f16 product, giving infinities and then
NaN; PyTorch accumulates in f32 and rounds only the result. The
attention scores are therefore computed in f32 (q and k converted),
then the softmax in f32, as transformers does.

Throughput to block 6, batches of 8 x 512 tokens (`throughput`, an
ignored test): Metal f32 about 9,600 tokens/s, Metal f16 about 9,100,
CPU f32 about 2,700. At that rate the paper's 98.3 M training tokens
take about 3 hours to extract; cached, they would be 140.6 GiB. So
training (`ret train`) extracts hidden states inside its loop from a token
stream, as the reference code does, and only evaluation sets are
cached as traces (`just capture`).

## Training: the Pythia run

`ret train` (`just train NAME`) runs the paper's Pythia-160M
configuration: 3,000 steps of 64 chunks of 512 tokens from the Pile
(work/data/pile-run, from `just prepare-data pile-run`; each chunk used
once, in file order), AdamW at 3e-4 with weight decay 0.01, 300 warmup
steps and a cosine to 10%, clipping at 1.0, the teacher's EMA from 0.99
to 0.996 over 1,000 updates, d_z 128, a one-layer causal encoder with 4
heads, the predictor 256 x 2, seed 42. Pythia runs in f16 to block 6
inside the loop; RET trains in f32. Every 200 steps it evaluates 500
held-out chunks (their states cached on the GPU in f16): the held-out
loss and the collapse watch (each dimension's variance over all
positions, and the effective rank of the centered macrostates, exp of
the entropy of the normalized singular values). Checkpoints are written
every 1,000 steps as `checkpoints/step-NNNNN/{model,teacher}-<sha8>.safetensors`.
The run's record (meta.json, log.jsonl, eval.jsonl) is committed in
runs/pythia160m-l6/; the checkpoints stay in work/.

Measured on `super`, Metal (2026-12-01/02):

| Measurement | Metal (super) | CUDA (RTX 3090) |
| ----------- | ------------- | --------------- |
| Wall time, 3,000 steps | 15,792 s (4 h 23 min) | not yet run |
| Throughput (tokens trained per second) | 6,225 | |
| Seconds per step: Pythia forward / RET step | 3.50 / 1.71 | |
| Peak allocated GPU memory | 1,402 MiB (of a 53,084 MiB recommended working set) | |
| Held-out loss, step 0 / 400 / 3,000 | 0.946 / 0.119 (the lowest) / 0.163 | |
| Effective rank of 128, step 0 / 1,000 / 3,000 | 113.0 / 39.6 (the lowest) / 58.4 | |
| Smallest dimension variance, lowest / final | 0.0145 (step 200) / 0.244 | |

The Pythia forward is two thirds of each step. Memory is small because
only one batch of hidden states exists at a time.

The CUDA column is for the lane in [cuda-lane.md](cuda-lane.md): the
same data (checked by SHA-256), settings and seed on an RTX 3090,
compared evaluation by evaluation. Expected agreement: the
initialization and data are identical, so the curves start equal and
drift only through f32 summation order; the parity tolerances below
(macrostates 1e-5, a 150-step loss curve 1e-3) apply to the parity
tests, while for the 3,000-step run the comparison records the largest
held-out-loss difference rather than gating on one.

## Qwen2 for Qwen2.5-14B-Instruct

The prediction experiments' backbone (the paper's Table 1:
Qwen2.5-14B-Instruct, the hook on `model.layers[23]`, 24 of its 48
blocks). `crates/ret-capture/src/qwen2.rs` follows transformers'
modeling_qwen2: token embeddings; per block the sequential residual
`x + attention(RMS1(x))`, then `x + MLP(RMS2(x))`; RMSNorm in f32,
cast back, then the gain; query, key and value projections with
biases, the output projection without; 40 query heads sharing 8
key-value heads (head width 128); rotary embeddings over the whole
head with base 1,000,000 (cos and sin in f32); the scores and the
softmax in f32, one key-value group at a time; the MLP
`down(silu(gate(x)) * up(x))`. It loads only the blocks up to the hook.
The hook's output is transformers' `output_hidden_states[k + 1]` for
every block but the last, where transformers applies the final norm
(fixtures/reference/qwen2-tiny's meta.txt): the reference's capture is
the hook, so truncating the model after block 23 changes nothing.

| Check (`crates/ret-capture/tests/qwen2.rs`, against fixtures/reference/qwen2-tiny: a random Qwen2 of 3 blocks, 4 heads sharing 2 key-value heads, weights committed) | Measured |
| ------------------------------------------------------------ | -------- |
| CPU f32 against transformers in f32, after each block | 7.6e-7 to 8.7e-7 of the largest magnitude |
| Metal f32 | 7.3e-7 to 8.2e-7 |
| Metal bf16 against f32 | 1.0e-2 to 2.5e-2 (random weights of size 0.15 amplify rounding) |
| CPU bf16 against transformers in bf16 | 2.2e-2 to 3.3e-2 |
| Blocks 0 and 2 | both differ from block 1 by more than 1% |

**The 14B check, settings (committed before its first number).** Four
conversations, the first two test conversations of each sycophancy
scenario (results.md section 21), their text built as the reference's
extraction builds it (`just qwen-fixtures real`). The truth is
transformers in f32 on the CPU, the hook on `model.layers[23]`; beside
it transformers in bf16 (the paper's precision) on the CPU. Tier B
runs on Metal in f32 and in bf16 (`just qwen-forward`), nothing else on
the GPU. Measured over every token of the four: the per-token relative
error `|a - t| / |t|` (median, 99th percentile, largest), the cosine,
and the largest difference over the largest magnitude; memory (the
process's peak footprint) and speed (load time, seconds per
conversation, tokens per second).

Reading rules:

1. Tier B in f32 against the truth: the per-token relative error's
   median at most 1e-4 and its largest at most 1e-3. If not, the
   forward is wrong on the real weights, and nothing goes on until it
   is found.
2. Tier B in bf16 against the truth: its median and 99th percentile
   each at most 1.5 times transformers bf16's against the truth. Then
   the capture is as faithful as the paper's own precision, and step
   5 captures in bf16. If not, the gap is recorded and the residual
   stream kept in f32 (or the cause found) before step 5.
3. A non-finite value anywhere fails the check.

**The 14B check, measured** (`runs/qwen-forward/metal-{f32,bf16}.json`;
7,358 tokens over the four conversations, 1,562 to 2,136 each):

| Against transformers in f32 (the truth) | Tier B Metal f32 | Tier B Metal bf16 | transformers bf16 (CPU) |
| --------------------------------------- | ---------------- | ----------------- | ----------------------- |
| Per-token relative error: median | 4.5e-6 | 1.02e-2 | 0.99e-2 |
| ... 99th percentile | 1.0e-5 | 2.4e-2 | 2.1e-2 |
| ... largest | 1.2e-4 | 0.19 | 0.28 |
| Cosine: smallest; median | 0.99999999; 1.0 | 0.982; 0.99995 | 0.963; 0.99995 |
| Largest difference over the largest magnitude | 1.0e-6 | 7.1e-3 | 7.1e-3 |
| Reading | rule 1 met | rule 2 met (1.03 and 1.18 times transformers bf16's) | |

Both bf16 runs give the same largest difference over the largest
magnitude: it falls on the largest values (Qwen's massive activations),
which both round to the same bfloat16. Tier B's bf16 errors are a
little above transformers' at the median and below them at the worst
tokens (its scores and softmax are in f32). So step 5 captures in
bf16.

| Cost (super, nothing else on the GPU) | Tier B Metal f32 | Tier B Metal bf16 | transformers f32 (CPU, 16 threads) | transformers bf16 (CPU) |
| ------------------------------------- | ---------------- | ----------------- | ---------------------------------- | ----------------------- |
| Load, blocks 0 to 23 | 13.1 s | 3.2 s | 10.5 s | about 0.1 s after the f32 run |
| Peak memory (footprint; largest resident) | 32.8 GiB; 42.2 GiB | 17.9 GiB; 29.7 GiB | 30.0 GiB resident (both runs) | |
| Seconds per conversation (the first includes warm-up) | 24.3, 8.1, 5.7, 5.6 | 7.4, 6.6, 4.5, 4.4 | 24.8, 10.8, 7.9, 8.0 | 113, 101, 73, 70 |
| Tokens per second, after the first | 256 to 279 | 316 to 352 | about 200 | about 21 |

At 340 tokens per second, the 26.0 M tokens of every sycophancy
conversation would take about 21 hours on super in bf16.

## Devices

| Host | Hardware | Backends | Role (plan R13) |
| ---- | -------- | -------- | --------------- |
| `super` | Mac Studio, Apple M1 Ultra (Mac13,2), 64 GB unified memory, a 48-core GPU, Metal 4; macOS (Darwin 27.2), rustc 1.100.0 | CPU (f64, f32), Metal (f32, f16, bf16) | everything but CUDA: parity, capture, Metal training |
| the RTX 3090 machine | NVIDIA RTX 3090, 24 GB | CPU, CUDA | CUDA training, as a lane on its own branch ([cuda-lane.md](cuda-lane.md)) |

Build with Metal on a Mac (`just build` adds `--features
ret-backend/metal`); `ret_backend::device(Want::Best)` picks the GPU
when present, `Want::Cpu` for parity runs.

## Tolerances

| Comparison | Precision | Tolerance | Measured |
| ---------- | --------- | --------- | -------- |
| Candle CPU gradients against finite differences | f64 | 1e-5 (relative, as Tier A's tests) | 4.7e-6 |
| Metal against CPU gradients | f32 against f64 | 1e-3 for now | 2.3e-5 |
| Tier B against Tier A (fixtures), largest difference over largest magnitude: macrostates | f64, CPU | 1e-9 (R6) | 8.5e-16 (gas), 6.9e-16 (chain) |
| ... the loss, every gradient | f64, CPU | 1e-9 | 1.1e-15 and 3.6e-15 (gas), 1.6e-16 and 4.2e-15 (chain) |
| ... model and teacher after 3 steps | f64, CPU | 1e-9 | 5.4e-16 and 4.3e-16 (gas) |
| ... the 150-step run: log, model, teacher | f64, CPU | 1e-9 | 5.3e-15, 4.2e-14, 9.4e-15 (gas); 3.2e-15, 1.5e-13, 4.9e-14 (chain) |
| The MLP encoder (fixtures/mlp/gas, from fixtures/mlp.xtl): the initial model from Systems' generator | f64, CPU | exact | equal |
| ... the loss, every gradient | f64, CPU | 1e-9 | 1.7e-15, 1.3e-15 |
| ... model and teacher after 3 steps | f64, CPU | 1e-9 | 2.5e-15 |
| ... the 150-step run: model and teacher, log, macrostates | f64, CPU | 1e-9 | 1.4e-12, 9.4e-14, 1.6e-12 |
| The attention encoder (the paper's depth 1, 4 heads; fixtures/attention/gas, from fixtures/attention.xtl): the initial model from Systems' generator | f64, CPU | exact | equal |
| ... the loss, every gradient | f64, CPU | 1e-9 | 3.2e-15, 2.5e-15 |
| ... model and teacher after 3 steps | f64, CPU | 1e-9 | 2.6e-15 |
| ... the 150-step run: model and teacher, log, macrostates | f64, CPU | 1e-9 | 8.8e-13, 1.3e-13, 2.4e-12 |
| The attention encoder (the paper's depth 1, 4 heads; fixtures/attention/gas, from fixtures/attention.xtl): the initial model from Systems' generator | f64, CPU | exact | equal |
| ... the loss, every gradient | f64, CPU | 1e-9 | 3.2e-15, 2.5e-15 |
| ... model and teacher after 3 steps | f64, CPU | 1e-9 | 2.6e-15 |
| ... the 150-step run: model and teacher, log, macrostates | f64, CPU | 1e-9 | 8.8e-13, 1.3e-13, 2.4e-12 |
| Probes with the ridge chosen on validation (fixtures/probes, from fixtures/probes.xtl; 21 probes on the gas and chain): the chosen ridge; every ridge's validation and test R^2 | f64, CPU | equal; 1e-9 | equal; 1.1e-12 |
| Metal against Tier A: macrostates | f32 | 1e-5 | 2.2e-7 (gas), 3.5e-7 (chain) |
| ... the 150-step loss curve | f32 | 1e-3 | 1.5e-4 (gas), 2.1e-5 (chain) |
| Tier B against the paper's own code (fixtures/reference/depth0, float64): macrostates, loss, gradients | f64, CPU | 1e-12 | 2.6e-16, 2.3e-16, 9.1e-16 |
| Tier B's transformer encoder (depth 1, 2 heads, rotary) against the paper's (fixtures/reference/depth1, float64): macrostates, loss, gradients | f64, CPU | 1e-12 | 5.8e-16, 2.4e-16, 1.3e-15 |
| Tier B's Qwen2 forward against transformers' (fixtures/reference/qwen2-tiny): the states after every block | f32, CPU and Metal | 1e-5 (Metal 1e-4) | 8.7e-7, 8.2e-7 |
| Qwen2.5-14B-Instruct's layer 23 against transformers f32 (four conversations), median and largest per-token relative error | f32, Metal | 1e-4, 1e-3 | 4.5e-6, 1.2e-4 |
| ... in bf16, median and 99th percentile against transformers bf16's (0.99e-2, 2.1e-2) | bf16, Metal | 1.5 times | 1.02e-2, 2.4e-2 |
| ... on Metal: macrostates | f32 | 1e-5 | 1.6e-7 |
| The gas experiment (`ret systems`; fixtures/scores/gas, from experiments/gas/main.xtl's protocol): split and initial model from Systems' generator | f64, CPU | exact | equal |
| ... every baseline's fit: PCA, random projection, average then PCA, linear autoencoder | f64, CPU | 1e-9 | 6.0e-15 at most (the projection exactly equal) |
| ... RET's training log and macrostates | f64, CPU | 1e-9 | 5.3e-15, 5.1e-14 |
| ... all 56 scores (7 representations by 8), absolute | f64, CPU | 1e-9 | 1.6e-10 (a probe whose value is -151; 3.8e-14 at most in RET's row) |
| ... on Metal: all 56 scores, absolute | f32 | 1e-2 | 2.4e-3 (RET's row, trained in f32; 4.6e-6 at most in the others) |
| ... on Metal: RET's macrostates | f32 | none set | 2.8e-3 |

`just parity` runs these (`crates/ret-model/tests/parity.rs`,
`crates/ret-model/tests/systems.rs`, `crates/ret-model/tests/mlp.rs` and `crates/ret-model/tests/attention.rs`)
and prints the numbers. Tier A's training of both fixtures takes about 27 seconds
in X_eTaL; the same 2 x 150 steps take a fraction of a second in Tier B
on the CPU. The gas experiment (seven representations trained
and scored) takes 158 s in X_eTaL and 0.84 s in Tier B on the CPU
(f64); on Metal (f32) 7.2 s, slower at this size than the CPU, each of
its thousands of small steps paying the GPU's dispatch cost.

Later steps add rows: the GPT-NeoX forward against the reference
environment, the paper's encoder, training runs on Metal and CUDA.
