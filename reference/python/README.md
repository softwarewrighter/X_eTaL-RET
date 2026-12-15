# The reference environment

The RET paper's own code, run in isolation (plan R7) to make fixtures
that Tier B is checked against: a second oracle beside Tier A.

- `scripts/reference.sh` (`just reference`) clones
  [github.com/ustaomeroglu/RET](https://github.com/ustaomeroglu/RET)
  (MIT) at commit `8eccd28bb3d4821dce08ff3899080ff73668bbb5` into
  `work/ret-reference`. It is imported from there, never installed,
  never edited.
- This directory is a uv project (Python only through uv): torch,
  transformers, numpy, pyyaml, safetensors. The reference package's own
  dependency list (wandb, datasets, spacy, accelerate, sae-lens and
  others) is not installed: the modules used here need none of them.
- `make_fixtures.py` (`just reference-fixtures`) writes
  `fixtures/reference/` in the trace text form (docs/trace-format.md),
  numbers as the shortest decimals that read back exactly:

| Directory | What |
| --------- | ---- |
| `pythia/` | Pythia-160M's hidden states at the paper's layer for two committed sentences (24 tokens each), through the reference `HiddenStateExtractor` (a forward hook on `gpt_neox.layers[6]`), in float32 and float16, with the token ids |
| `depth0/` | the reference `CausalTransformerEncoder` with 0 layers (d_h 8, z 4) and `Predictor` (16 by 2), float64, seed 0; a perturbed copy as the teacher; the macrostates, the reference `l1_prediction_loss`, every gradient |
| `depth1/` | the same with 1 transformer layer (2 heads, RoPE), seed 1: the paper's encoder in small, for Saga 2 step 6 |

`phases_fixture.py` (`just phases-fixture`) runs the reference's
clustering into phases (evaluation/clustering/core.py: the
preprocessor, scikit-learn's MiniBatchKMeans by `partial_fit`,
`predict_with_scores`, the transition, usage and dwell statistics,
`compute_hybrid_hierarchy`) on seeded macrostates, and writes
`fixtures/reference/phases/fixture.json` (docs/phases.md). It adds
scikit-learn, SciPy and matplotlib (the reference's clustering package
imports its plotting) to this environment.

`prepare_data.py` (`just prepare-data`) tokenizes text for capture,
as the reference code does: the uncopyrighted Pile (a 64 MiB range of
its first shard: 2,000 training and 500 held-out 512-token chunks, in
file order, where the reference shuffles a stream), the first 200
TinyStories validation stories, the 100 NuminaMath-CoT test problems
with solutions, and this repository's planted-scene prompts
(data/prompts/planted_scenes.json) with each scene's first token. It
adds zstandard, pyarrow and requests to this environment.

`sycophancy_data.py` (`just sycophancy-data`) reads the sycophancy
data released in the reference's repository
(`data/sycophancy/augmented_*`, Qwen2.5-14B-Instruct's conversations
and the judge's labels) through the reference's own label, split,
token-boundary and token-index functions, with the model's tokenizer
(the model itself is not loaded), and writes only counts to
`runs/sycophancy-data/counts.json` (docs/results.md section 21). It
fails if the conversation counts are not the paper's.

`qwen_fixtures.py` (`just qwen-fixtures tiny|real`) makes the Qwen2
references: `tiny` writes fixtures/reference/qwen2-tiny (a seeded
random Qwen2 of 3 blocks, its weights and the states after each block
through the reference's forward hook, committed; no data); `real`
writes Qwen2.5-14B-Instruct's layer-23 states for four sycophancy test
conversations, in f32 and bf16 on the CPU with only blocks 0 to 23
loaded, to work/qwen-forward (never published; about 30 GiB of RAM,
7 minutes).

`supervision_fixtures.py` (`just supervision-fixtures`) runs the
reference's supervised head and loss (`SupervisionRewardHead`,
`supervision_reward_loss`, float64, with autograd's gradients), its
binary probes (`DOMProbe`, `LinearProbe` with one batch of every row)
and `compute_metrics`' balanced accuracy on small seeded inputs, into
fixtures/reference/supervision (committed; no data): the oracle of the
Supervision and Classify libraries.

It also writes `padded0/` and `padded1/`: RET's prediction loss on a
padded batch (trajectories of 6, 4 and 2 valid steps) as the
reference trainer computes it with an attention mask
(`masked_prediction_loss`), with every gradient: the oracle of Ret's
`rt:m_askedLoss` and Tier B's `ret_model::padded`.

`qwen_fixtures.py tiny-generate` (`just qwen-fixtures tiny-generate`)
adds to the committed random Qwen2 what the whole model gives: the
logits after the final norm and `lm_head` and a greedy continuation, in
float32 and bfloat16, the oracle of Tier B's decoding.

`coding_prompts.py` (`just coding-prompts`, `just coding-label`) builds
the coding experiment's prompts through Qwen2.5-14B-Instruct's tokenizer
and chat template (the model is not loaded) and decodes its responses,
in work/coding (never published; experiments/coding/README.md).

What it showed (also in docs/gpu-backends.md and docs/results.md):

- The paper's "layer 6" hook equals transformers'
  `output_hidden_states[7]` exactly: the residual stream after the
  seventh decoder block, entry 0 being the embeddings.
- Loading the model in float16 (the paper's configuration) moves the
  hidden states by up to 6.1e-4 of their largest magnitude.
- Tier B's depth-0 model gives the reference depth-0 model's
  macrostates, loss and gradients to 1e-15
  (`crates/ret-model/tests/parity.rs`): Tier A is the authors' model at
  depth 0.

Versions recorded in each fixture's `meta.txt` (Python 3.12, torch
2.15.0, transformers 5.25.0, numpy 2.5.5; Pythia-160M revision
`50f5173d932e8e61f858120bcb800b97af589f46`). The first run downloads
Pythia-160M (375 MB) and takes about 30 seconds on the Mac Studio's
CPU; later runs about 2 seconds.
