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
| Differentiate Tier A's model | `cpu_f64_autodiff_matches_finite_differences`: Candle's backward of Tier A's loss (linear, LayerNorm, exact GELU via `gelu_erf`, the residual block, mean absolute error, the teacher detached), D 3, K 3, H 4 | all 85 parameter gradients within 4.7e-6 of central finite differences (by `max \|g - fd\| / max(1e-3, \|g\| + \|fd\|)`), on the CPU in f64 |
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

## GPT-NeoX for Pythia-160M

From the model's `config.json` (`EleutherAI/pythia-160m`): 12 layers, 12
heads, hidden size 768, intermediate 3072, exact GELU (`"gelu"`),
LayerNorm eps 1e-5, rotary embeddings on 25% of each head's 64
dimensions (16) with base 10000, `use_parallel_residual: true`
(`x + attention(LN1(x)) + MLP(LN2(x))`), untied input and output
embeddings, vocabulary 50,304, weights stored as float16. The paper
hooks the output of block 6 (`layer_index: 6` in its config, a forward
hook on `layers[6]`: the residual stream after the seventh block,
counting from 0). Step 5 checks which block that is against the
reference environment's hidden states before capturing anything.

## Devices

| Host | Hardware | Backends | Role (plan R13) |
| ---- | -------- | -------- | --------------- |
| `super` | Mac Studio, Apple M1 Ultra (Mac13,2), 64 GB unified memory, a 48-core GPU, Metal 4; macOS (Darwin 27.2), rustc 1.100.0 | CPU (f64, f32), Metal (f32, f16, bf16) | everything but CUDA: parity, capture, Metal training |
| the RTX 3090 machine | NVIDIA RTX 3090, 24 GB | CPU, CUDA | CUDA training, as a lane on its own branch (Saga 2 step 7) |

Build with Metal on a Mac (`just build` adds `--features
ret-backend/metal`); `ret_backend::device(Want::Best)` picks the GPU
when present, `Want::Cpu` for parity runs.

## Tolerances

| Comparison | Precision | Tolerance | Measured |
| ---------- | --------- | --------- | -------- |
| Candle CPU gradients against finite differences | f64 | 1e-5 (relative, as Tier A's tests) | 4.7e-6 |
| Metal against CPU gradients | f32 against f64 | 1e-3 for now | 2.3e-5 |
| Tier B against Tier A (fixtures) | f64, CPU | 1e-9 (R6) | step 3 |

Later steps add rows: the GPT-NeoX forward against the reference
environment, the paper's encoder, training runs on Metal and CUDA.
