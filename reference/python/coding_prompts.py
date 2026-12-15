"""The coding-outcomes prompts and responses (experiments/coding/README.md),
through Qwen2.5-14B-Instruct's own tokenizer and chat template (the
model itself is not loaded).

`just coding-prompts` writes work/coding/prompts.json: for each task of
experiments/coding/tasks (scripts/coding.py reads them), the system
message (X_eTaL's tour, docs/learn-xetal.xtl at XETAL_COMMIT) and the
user message below, as the token ids the chat template gives with the
assistant's turn opened. `just coding-decode` reads the generated ids
(work/coding/generations.json, `ret generate`) and writes their text to
work/coding/responses.json. `just coding-checks` first runs `g1`: the
whole model in bfloat16 on the CPU (transformers) on task 01's prompt,
its greedy continuation of 16 tokens and the logits at the prompt's
last position and at each continuation position, into
work/coding/g1.safetensors, which `ret generate-checks` compares with
Tier B's. Nothing here is published.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
MODEL = "Qwen/Qwen2.5-14B-Instruct"
REVISION = "cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8"
WORK = ROOT / "work" / "coding"

SYSTEM = (
    "You write programs in X_eTaL, an array language. Here is a short tour "
    "of it: a program whose comments say what each line prints.\n\n```\n{tour}```"
)
USER = (
    "Write an X_eTaL definition of `{name}`: {task}. For example, `{call}` "
    "gives {gives}. Answer with one X_eTaL code block that defines {name}, "
    "and nothing else."
)


def coding():
    spec = importlib.util.spec_from_file_location("coding", ROOT / "scripts" / "coding.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def tokenizer():
    return AutoTokenizer.from_pretrained(MODEL, revision=REVISION)


def prompts() -> None:
    tour = (ROOT / "work" / "xetal" / "docs" / "learn-xetal.xtl").read_text()
    tok = tokenizer()
    out = []
    for t in coding().tasks():
        messages = [
            {"role": "system", "content": SYSTEM.format(tour=tour)},
            {"role": "user", "content": USER.format(**t)},
        ]
        ids = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=True)
        if not isinstance(ids, list):
            ids = ids["input_ids"]
        out.append({"task": t["id"], "name": t["name"], "ids": [int(x) for x in ids]})
    stop = [tok.convert_tokens_to_ids(x) for x in ("<|im_end|>", "<|endoftext|>")]
    WORK.mkdir(parents=True, exist_ok=True)
    meta = {"model": MODEL, "revision": REVISION,
            "xetal_commit": (ROOT / "XETAL_COMMIT").read_text().strip(),
            "stop": stop, "system": SYSTEM, "user": USER}
    (WORK / "prompts.json").write_text(json.dumps({"meta": meta, "prompts": out}))
    lens = [len(p["ids"]) for p in out]
    print(f"coding-prompts: {len(out)} prompts, {min(lens)} to {max(lens)} tokens; stop ids {stop}")


def decode() -> None:
    tok = tokenizer()
    gens = json.loads((WORK / "generations.json").read_text())
    out = []
    for g in gens["generations"]:
        for s, ids in enumerate(g["rows"]):
            out.append({"task": g["task"], "sample": s, "tokens": len(ids),
                        "text": tok.decode(ids, skip_special_tokens=True)})
    (WORK / "responses.json").write_text(json.dumps(out))
    print(f"coding-decode: {len(out)} responses")


def g1() -> None:
    import time

    import numpy as np
    import torch
    from safetensors.numpy import save_file
    from transformers import AutoModelForCausalLM

    import transformers

    p = json.loads((WORK / "prompts.json").read_text())["prompts"][0]
    ids = torch.tensor([p["ids"]])
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype=torch.bfloat16).eval()
    with torch.no_grad():
        full = model.generate(ids, max_new_tokens=16, do_sample=False, pad_token_id=151643)
        n = full.shape[1] - ids.shape[1] + 1
        logits = model(full, logits_to_keep=n).logits[0].float().numpy()
    save_file({"ids": full[0].numpy().astype(np.int64), "logits": logits.astype(np.float32),
               "prompt_tokens": np.asarray([ids.shape[1]], dtype=np.int64)},
              str(WORK / "g1.safetensors"))
    (WORK / "g1.json").write_text(json.dumps({
        "task": p["task"], "prompt_tokens": ids.shape[1], "continuation": int(full.shape[1] - ids.shape[1]),
        "transformers": transformers.__version__, "torch": torch.__version__,
        "dtype": "bfloat16", "device": "cpu", "seconds": round(time.time() - t0, 1)}) + "\n")
    print(f"coding g1: {p['task']}, {ids.shape[1]} prompt tokens, {full.shape[1] - ids.shape[1]} greedy tokens, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    {"prompts": prompts, "decode": decode, "g1": g1}[sys.argv[1]]()
