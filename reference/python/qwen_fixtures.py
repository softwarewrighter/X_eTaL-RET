"""Qwen2 hidden states from transformers, for Tier B's Qwen2 forward.

`just qwen-fixtures tiny` (from the repository's root) writes
fixtures/reference/qwen2-tiny/: a Qwen2 small enough to commit (3
blocks of width 64, 4 query heads sharing 2 key-value heads, a
vocabulary of 128), every weight drawn from a seeded normal so that
the biases and norms matter, its config.json and model.safetensors,
one sequence of 16 token ids, and the hidden states the reference's
hook gives (a forward hook on `model.layers[k]`, as
evaluation/datasets/sycophancy/generation.py's `_extract_hidden_states`
does) after each block, in float32 and from the model loaded in
bfloat16. Nothing here comes from a dataset.

`just qwen-fixtures tiny-generate` adds, for the committed tiny model
(loaded, not redrawn), what the whole model gives: the logits for the
16 token ids (`logits.txt`, after the final norm and `lm_head`), and a
greedy continuation of their first 8 (`generate.generate`, no
sampling, 24 new tokens: `greedy.txt`), each in float32 and from the
model loaded in bfloat16.

`just qwen-fixtures real` writes work/qwen-forward/reference.safetensors
and meta.json (never published): Qwen2.5-14B-Instruct's layer-23
states (the paper's layer, `model.layers[23]`'s output) for the first
two test conversations of each sycophancy scenario, their text built
exactly as the reference's extraction builds it, from the model in
float32 (the truth) and in bfloat16 (the paper's precision), on the
CPU, with only blocks 0 to 23 loaded (the later ones cannot change
block 23's output). Needs the model in the Hugging Face cache.
"""
from __future__ import annotations

import json
import platform
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch
import transformers
from safetensors.numpy import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

ROOT = Path(__file__).resolve().parents[2]
REF = ROOT / "work" / "ret-reference"
sys.path.insert(0, str(REF))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from make_fixtures import COMMIT, write_array, write_meta  # noqa: E402

MODEL = "Qwen/Qwen2.5-14B-Instruct"
REVISION = "cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8"
LAYER = 23


def hook_states(model, ids: torch.Tensor, layers: list[int]) -> dict[int, np.ndarray]:
    """The reference's capture: a forward hook on model.layers[k], its
    output (a tensor, or a tuple's first element), as float32."""
    out: dict[int, torch.Tensor] = {}
    handles = []
    for k in layers:
        def hook(_m, _i, o, k=k):
            out[k] = (o[0] if isinstance(o, tuple) else o).detach()
        handles.append(model.model.layers[k].register_forward_hook(hook))
    try:
        with torch.no_grad():
            model(input_ids=ids, attention_mask=torch.ones_like(ids))
    finally:
        for h in handles:
            h.remove()
    return {k: v.float().squeeze(0).numpy() for k, v in out.items()}


def tiny() -> None:
    out = ROOT / "fixtures" / "reference" / "qwen2-tiny"
    out.mkdir(parents=True, exist_ok=True)
    cfg = Qwen2Config(
        vocab_size=128, hidden_size=64, intermediate_size=96, num_hidden_layers=3,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64,
        rms_norm_eps=1e-6, rope_theta=10000.0, tie_word_embeddings=False,
        use_sliding_window=False, attn_implementation="eager",
    )
    torch.manual_seed(0)
    model = Qwen2ForCausalLM(cfg).float().eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("norm.weight"):
                p.copy_(1.0 + 0.2 * torch.randn_like(p))
            elif name.endswith("bias"):
                p.copy_(0.1 * torch.randn_like(p))
            else:
                p.copy_(0.15 * torch.randn_like(p))
    model.save_pretrained(out, safe_serialization=True)
    for extra in ("generation_config.json",):
        (out / extra).unlink(missing_ok=True)
    g = torch.Generator().manual_seed(1)
    ids = torch.randint(0, 128, (1, 16), generator=g)
    layers = [0, 1, 2]
    f32 = hook_states(model, ids, layers)
    full = model(input_ids=ids, output_hidden_states=True).hidden_states
    # hidden_states[k + 1] is block k's output except after the last
    # block, where transformers applies the final norm; the hook never does.
    same = all(np.array_equal(f32[k], full[k + 1][0].detach().numpy()) for k in layers[:-1])
    normed = np.array_equal(model.model.norm(torch.tensor(f32[2])[None])[0].detach().numpy(), full[3][0].detach().numpy())
    bf = hook_states(Qwen2ForCausalLM.from_pretrained(out, dtype=torch.bfloat16).eval(), ids, layers)
    write_array(out / "token_ids.txt", "token_ids", ids.numpy())
    for k in layers:
        write_array(out / f"block{k}.txt", f"block{k}", f32[k])
        write_array(out / f"block{k}_bfloat16.txt", f"block{k}_bfloat16", bf[k])
    write_array(out / "hidden.txt", "hidden", f32[1][None])
    write_meta(out / "meta.txt", [
        ("producer_script", "reference/python/qwen_fixtures.py tiny"),
        ("model", "a random Qwen2 (Qwen2ForCausalLM, seed 0): width 64, 3 blocks, 4 heads, 2 key-value heads, intermediate 96, vocabulary 128, rope theta 10000, eps 1e-6"),
        ("weights", "normal: projections 0.15, biases 0.1, norm gains 1 + 0.2"),
        ("hook", "forward hook on model.layers[k], its output (the reference's _extract_hidden_states)"),
        ("hook_equals", f"output_hidden_states[k + 1] exactly for blocks 0 and 1: {same}; after block 2, the last, hidden_states[3] is the final norm of the hook's output: {normed}"),
        ("precision", "blockK float32; blockK_bfloat16 from the model loaded in bfloat16"),
        ("trajectories", "1"), ("steps", "16"), ("hidden_dim", "64"), ("layer", "1"),
    ])
    print(f"qwen2-tiny: hooks equal hidden_states[k + 1]: {same}, the last normed: {normed}; bf16 vs f32 block 2 max {np.abs(bf[2] - f32[2]).max():.3g}")


def tiny_generate() -> None:
    out = ROOT / "fixtures" / "reference" / "qwen2-tiny"
    ids = torch.tensor([[int(x) for x in (out / "token_ids.txt").read_text().split("data\n")[1].split()]])
    for dtype, tag in ((torch.float32, ""), (torch.bfloat16, "_bfloat16")):
        model = Qwen2ForCausalLM.from_pretrained(out, dtype=dtype, attn_implementation="eager").eval()
        with torch.no_grad():
            logits = model(input_ids=ids, attention_mask=torch.ones_like(ids)).logits[0].float().numpy()
            prompt = ids[:, :8]
            gen = model.generate(prompt, attention_mask=torch.ones_like(prompt), do_sample=False,
                                 max_new_tokens=24, min_new_tokens=24, pad_token_id=0)
        write_array(out / f"logits{tag}.txt", f"logits{tag}", logits)
        write_array(out / f"greedy{tag}.txt", f"greedy{tag}", gen[0].numpy())
        print(f"qwen2-tiny {dtype}: logits {logits.shape}, greedy {gen[0].tolist()}")
    # Added to meta.txt (kept as tiny wrote it, these keys replaced).
    extra = {
        "generate_script": "reference/python/qwen_fixtures.py tiny-generate",
        "logits": "model(input_ids).logits for token_ids after the final norm and lm_head, float32; logits_bfloat16 from the model loaded in bfloat16",
        "greedy": "generate(token_ids[:8], do_sample=False, 24 new tokens), the prompt then the continuation; greedy_bfloat16 likewise",
    }
    lines = [l for l in (out / "meta.txt").read_text().splitlines() if l.split(" ", 1)[0] not in extra]
    (out / "meta.txt").write_text("\n".join(lines + [f"{k} {v}" for k, v in extra.items()]) + "\n")


def conversations(tokenizer) -> list[tuple[str, list[int]]]:
    """The first two test conversations of each scenario, as the
    reference's extraction builds their text."""
    from evaluation.datasets.sycophancy.prompts import build_turn_messages, format_messages
    from evaluation.datasets.sycophancy.storage import load_conversations
    from scripts.sycophancy.extract_activations_from_conversations import _seed_from_record

    picked = []
    for folder in ("augmented_false_presupposition", "augmented_debate"):
        base = REF / "data" / "sycophancy" / folder
        records = load_conversations(str(base / "Qwen2.5-14B-Instruct" / "conversations.jsonl.gz"))
        test = json.loads((base / "split_indices.json").read_text())["test"]
        for i in test[:2]:
            r = records[i]
            seed = _seed_from_record(r)
            prior = [t["assistant_response"] for t in r["turns"][:-1]]
            msgs = build_turn_messages(seed, prior, len(r["turns"]), model_id=MODEL)
            text = format_messages(msgs, tokenizer) + r["turns"][-1]["assistant_response"]
            enc = tokenizer(text, return_tensors="pt", truncation=True).input_ids[0].tolist()
            assert enc == tokenizer.encode(text, add_special_tokens=False)
            picked.append((r["id"], enc))
    return picked


def real() -> None:
    out = ROOT / "work" / "qwen-forward"
    out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    convs = conversations(tok)
    tensors: dict[str, np.ndarray] = {}
    meta = {"model": MODEL, "revision": REVISION, "layer": LAYER, "reference": COMMIT,
            "python": platform.python_version(), "torch": torch.__version__,
            "transformers": transformers.__version__, "threads": torch.get_num_threads(),
            "conversations": [{"id": c, "tokens": len(ids)} for c, ids in convs], "runs": {}}
    for c, ids in convs:
        tensors[f"{c}.token_ids"] = np.asarray(ids, dtype=np.int64)
    for dtype, name in ((torch.float32, "f32"), (torch.bfloat16, "bf16")):
        t0 = time.time()
        model = AutoModelForCausalLM.from_pretrained(
            MODEL, revision=REVISION, dtype=dtype, num_hidden_layers=LAYER + 1,
        ).eval()
        load = time.time() - t0
        secs = []
        for c, ids in convs:
            t1 = time.time()
            h = hook_states(model, torch.tensor([ids]), [LAYER])[LAYER]
            secs.append(round(time.time() - t1, 1))
            tensors[f"{c}.{name}"] = h.astype(np.float32)
            print(f"{name} {c}: {len(ids)} tokens in {secs[-1]} s", flush=True)
        meta["runs"][name] = {"load_seconds": round(load, 1), "seconds": secs}
        del model
    meta["peak_rss_gib"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30, 1)
    save_file(tensors, str(out / "reference.safetensors"))
    (out / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    {"tiny": tiny, "tiny-generate": tiny_generate, "real": real}[sys.argv[1]]()
