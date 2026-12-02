# The CUDA lane: the Pythia run on an RTX 3090

Instructions for an agent (or a person) on the RTX 3090 machine. They
repeat the Pythia-160M RET run that `super` ran on Metal
([gpu-backends.md](gpu-backends.md), "Training: the Pythia run"),
on CUDA, and record the differences. Nothing here has been run on CUDA
yet; this repository's main machine has no NVIDIA GPU.

## The lane

Work on a branch of its own, never on `main` directly, with the
agentrail lane prefix `rtx3090` (CLAUDE.md, "Working a branch in
parallel with another agent"):

```sh
git clone https://github.com/softwarewrighter/X_eTaL-RET
cd X_eTaL-RET
git switch -c feat/rtx3090-cuda
agentrail init               # a saga for the lane (its steps: the list below)
agentrail rename prefix rtx3090   # namespace its steps, so the merge cannot collide
```

When the lane is done: `agentrail complete --done`, `agentrail archive
--reason "rtx3090 lane merged upstream"`, rename the branch
`pr/rtx3090-cuda`, push it and open a pull request.

## Requirements

- An NVIDIA driver and the CUDA toolkit (12.x) with `nvcc` on the path
  (Candle's `cuda` feature builds kernels through cudarc).
- Rust (the version in docs/gpu-backends.md, "Devices", or newer),
  [uv](https://docs.astral.sh/uv/) and [just](https://just.systems).
- About 1 GB of disk for the token files and 1 GB for Pythia-160M in
  the Hugging Face cache.

## Steps

1. **A `cuda` feature.** Candle supports CUDA through
   `candle-core/cuda`. Add, alongside each crate's `metal` feature,
   `cuda = ["candle-core/cuda"]` in `ret-backend`, `ret-model` and
   `ret-capture`, and `cuda = ["ret-capture/cuda", "ret-backend/cuda",
   "ret-model/cuda"]` in `ret-cli`. In `ret-backend`, add `Want::Cuda`
   (`Device::new_cuda(0)`), let `Want::Best` try CUDA, accept `cuda` in
   `ret-cli`'s device names, and report memory through cudarc's
   `mem_get_info` in `memory()`. Teach `scripts/rust-check.sh`,
   `scripts/train.sh` and the justfile's `parity` and `build` recipes
   to use `--features cuda` where `nvidia-smi` answers.
2. **Parity first.** `crates/ret-model/tests/parity.rs` has Metal tests
   (`metal_*`): add the same tests for CUDA (f32 against Tier A's
   fixtures and the reference encoder), with the tolerances of
   gpu-backends.md's table (macrostates 1e-5, the 150-step loss curve
   1e-3). Also `crates/ret-capture/tests/pythia.rs`'s f32 and f16 checks
   against fixtures/reference/pythia on CUDA (tolerances: f32 1e-5,
   f16 1e-3). Record every measured number.
3. **The data.** `just prepare-data pile-run` writes
   work/data/pile-run/{train,heldout}.u16. Check both files' SHA-256
   against data/manifests/pile-run.json: they must be identical to
   super's, so both runs see the same tokens in the same order.
4. **The run.** `just train pythia160m-l6-cuda --device cuda` (the
   paper's settings are the defaults: 3,000 steps of 64 chunks of 512
   tokens, AdamW 3e-4, weight decay 0.01, warmup 300, cosine to 10%,
   clipping 1.0, EMA 0.99 to 0.996 over 1,000 steps, d_z 128, the
   predictor 256 x 2, seed 42, Pythia in f16 and RET in f32). On 24 GB,
   if memory runs short, lower `--llm-batch` (Pythia's forward is the
   largest user), not `--batch`, which would change the run.
5. **Compare** with super's run (runs/pythia160m-l6/): the held-out
   loss and the collapse watch at every evaluation (eval.jsonl), and
   the training loss curve (log.jsonl). The same initialization and
   data make the curves comparable step for step; f32 kernels differ
   in order of summation, so they will drift apart slowly. Record the
   largest difference of the held-out loss, the final effective rank
   on both, the throughput (tokens/s, seconds per step for Pythia and
   for RET) and the memory.
6. **Record**: the run's record in runs/pythia160m-l6-cuda/ (commit it;
   checkpoints stay in work/), the measurements in gpu-backends.md
   (a CUDA column beside Metal's) and docs/results.md (with their
   source), a line in CHANGES.md per commit. Run `just gate` before
   each commit.

## What not to do

- Do not change the run's settings, data or seed: the point is the
  same run on another backend.
- Do not commit token files, traces or checkpoints (work/ is ignored).
- Do not edit `.agentrail/` files by hand, and do not merge into
  `main` yourself: the pull request is the handoff.
