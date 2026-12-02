#!/usr/bin/env -S uv run --project reference/python python3
"""Export the site's data (site/data/*.json, committed) from measured
results only: the recorded experiment outputs (experiments/*/baselines)
and the captured planted-scene traces (work/traces/planted-scenes, from
`just capture`). Run with `just site-data`; the site itself
(scripts/pages.py) then builds from the committed JSON alone.

- experiments.json: every row of the four recorded experiment outputs,
  by column.
- planted.json: for each planted-scene prompt (our own text), the tokens
  as text, the scene starts, the cosine similarity of Pythia-160M's
  layer-6 hidden states between every two positions, a 2-D PCA
  projection (fitted on every planted token together), and this
  project's within-scene minus between-scene similarity. Hidden states
  only: no RET macrostates exist for these yet.
"""
import json
import re
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "site" / "data"


def experiments() -> dict:
    out = {}
    for system in ["gas", "chain"]:
        for name in ["main", "sensitivity"]:
            text = (ROOT / "experiments" / system / "baselines" / f"{name}.out").read_text()
            cols = next(line for line in text.splitlines() if line.startswith("columns: "))[len("columns: "):].split(", ")
            rows = []
            for line in text.splitlines():
                if line.startswith(("trajectories", "RET training", "columns")):
                    continue
                words = line.split()
                k = len(words) - len(cols)
                if k > 0 and all(re.fullmatch(r"-?[0-9]+(\.[0-9]+)?", w) for w in words[k:]):
                    rows.append({"name": " ".join(words[:k]), "values": [float(x) for x in words[k:]]})
            out[f"{system}-{name}"] = {"columns": cols, "rows": rows, "source": f"experiments/{system}/{name}.xtl (recorded output)"}
    return out


def planted() -> dict:
    d = ROOT / "work" / "traces" / "planted-scenes"
    meta = json.loads((d / "meta.json").read_text())
    index = [json.loads(line) for line in (d / "index.jsonl").read_text().splitlines() if line.strip()]
    tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-160m")
    shards = {}
    states = []
    for line in index:
        if line["shard"] not in shards:
            shards[line["shard"]] = load_file(str(d / line["shard"]))
        states.append(shards[line["shard"]][line["tensor"]].astype(np.float64))
    # A few positions (the first token, the first full stop) carry hidden
    # states of very large norm, as GPT-style models do (often called
    # attention sinks or massive activations); they would dominate the PCA
    # and the similarity averages, so positions above 5 times the median
    # norm are set aside there (and named on the page).
    norms = np.concatenate([np.linalg.norm(h, axis=1) for h in states])
    limit = 5 * np.median(norms)
    keep = [np.linalg.norm(h, axis=1) <= limit for h in states]
    allx = np.concatenate([h[k] for h, k in zip(states, keep)])
    mean = allx.mean(0)
    _, _, vt = np.linalg.svd(allx - mean, full_matrices=False)
    prompts = []
    for line, h, k in zip(index, states, keep):
        n = h / np.linalg.norm(h, axis=1, keepdims=True)
        sim = n @ n.T
        b = line["boundaries"] + [len(h)]
        scene = np.zeros(len(h), dtype=int)
        for j in range(len(b) - 1):
            scene[b[j]:b[j + 1]] = j
        same = scene[:, None] == scene[None, :]
        off = ~np.eye(len(h), dtype=bool)
        both = k[:, None] & k[None, :]
        contrast = float(sim[same & off & both].mean() - sim[~same & both].mean())
        xy = (h - mean) @ vt[:2].T
        prompts.append({
            "id": line["source"],
            "tokens": [tok.decode([t]) for t in line["token_ids"]],
            "boundaries": line["boundaries"],
            "similarity": np.round(sim, 3).tolist(),
            "pca": np.round(xy, 2).tolist(),
            "outliers": [int(i) for i in np.where(~k)[0]],
            "within_minus_between": round(contrast, 4),
        })
    return {
        "model": meta.get("model"), "revision": meta.get("revision"), "layer": meta.get("layer"),
        "hook": meta.get("hook"), "precision": meta.get("precision"),
        "measure": "within-scene minus between-scene mean cosine similarity of the raw hidden states, the outlier positions left out (this project's measure; the paper's boundary contrast is a later step)",
        "outlier_rule": "a hidden state of norm above 5 times the median norm",
        "prompts": prompts,
    }


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "experiments.json").write_text(json.dumps(experiments(), indent=1) + "\n")
    p = planted()
    (OUT / "planted.json").write_text(json.dumps(p, separators=(",", ":")) + "\n")
    print("site/data: experiments.json, planted.json (" + ", ".join(f"{q['id']} {q['within_minus_between']}" for q in p["prompts"]) + ")")
