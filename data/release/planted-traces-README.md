# Planted-scene traces: Pythia-160M layer 6 and RET macrostates

Twelve short stories, each made of three scenes that change abruptly,
run through Pythia-160M, with the hidden states at its layer 6 and the
macrostates of two RET encoders trained on them. These are the data
behind the boundary-contrast results of X_eTaL-RET
(https://github.com/softwarewrighter/X_eTaL-RET, docs/experiments.md
section 2) and its live explorer
(https://softwarewrighter.github.io/X_eTaL-RET/explorer.html).

## Contents

| Directory | What | Per token |
| --------- | ---- | --------- |
| traces/paper-stories | the paper's six stories (the RET reference code's data/abrupt_change_stories.json), Pythia-160M's layer-6 hidden states | 768 values, f16 |
| traces/paper-stories-pythia160m-l6 | the same stories' RET macrostates, the paper's encoder (one causal transformer layer), step 3,000 | 128 values, f32 |
| traces/paper-stories-pythia160m-l6-d0 | the same with the encoder at depth 0 (pointwise), this project's ablation | 128 values, f32 |
| traces/planted-scenes, -pythia160m-l6, -pythia160m-l6-d0 | the same three for this project's six planted-scene prompts | as above |
| data/paper-stories/tokens.jsonl, data/planted-scenes/tokens.jsonl | each story's token ids and scene boundaries | |

The hidden states are the residual stream after block 6
(transformers' `output_hidden_states[7]`) of EleutherAI/pythia-160m at
revision 50f5173d, computed in f16 on Apple Metal by this project's
native GPT-NeoX forward (within 4.3e-4 of the reference extractor in
f16). The paper's stories begin with the BOS token (id 0); their
`boundaries` count from the first token after it. This project's
prompts have no BOS; their `boundaries` count from token 0. Each
boundary is the first token of a scene.

The RET encoders were trained on 3,000 steps of 64 chunks of 512
Pile tokens with the paper's settings; the macrostates come from each
checkpoint's student encoder, run on each story whole (causally).

## Reading the files

Each trace directory is the native form of docs/trace-format.md in the
repository: `meta.json` (provenance), `index.jsonl` (one line per
story: its id, source, length, token ids, and the tensor holding it)
and a safetensors shard. In Python:

```python
import json
from safetensors.numpy import load_file

d = "traces/paper-stories-pythia160m-l6"
shard = load_file(f"{d}/hidden-00000.safetensors")
for line in open(f"{d}/index.jsonl"):
    e = json.loads(line)
    z = shard[e["tensor"]]          # [length, 128]
    print(e["source"], z.shape)
```

`ret trace info DIR` (the repository's `ret-cli`) describes a trace.
SHA256SUMS lists every file's SHA-256.

## Licenses

- The paper's six stories: the RET reference code, MIT,
  Copyright (c) 2026 Muhammed Ustaomeroglu (LICENSE-ret-reference).
- This project's six prompts, the traces, the macrostates and this
  README: MIT, Copyright (c) 2026 Michael A Wright (LICENSE).
- Pythia-160M, which computed the hidden states: Apache-2.0
  (EleutherAI).
