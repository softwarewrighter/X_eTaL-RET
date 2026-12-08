#!/usr/bin/env -S uv run --project reference/python python3
"""Export the site's data (site/data/*.json, committed) from measured
results only: the recorded experiment outputs (experiments/*/baselines)
and the captured planted-scene traces (work/traces/planted-scenes, from
`just capture`). Run with `just site-data`; the site itself
(scripts/pages.py) then builds from the committed JSON alone.

- experiments.json: every row of the four recorded experiment outputs,
  by column, and a table per system of the collision experiment
  (runs/collisions), the MLP encoder experiment's (runs/mlp-encoder),
  the attention encoder experiment's (runs/attention-encoder)
  and the validated-probes experiment's (runs/probes); and the first
  experiment's probes revisited (experiments/*/baselines/probes.out),
  each with the ridge fixed and chosen on validation.
- training.json: the Pythia run's record (runs/pythia160m-l6, from
  `just train`): every held-out evaluation, every fifth step of the
  log, a summary.
- planted.json: the planted-scene stories (the paper's six and this
  project's six) in each representation (raw hidden states, RET at
  depth 1 and 0 when traced): tokens, scene starts, the paper's
  median-centered cosine matrix, a 2-D PCA, the recorded boundary
  contrast (runs/replicate). The live explorer computes these itself
  from the published traces; crates/ret-views' tests check it against
  this file.
- pca.json: the 2-D PCA bases (mean and two components, per
  representation) the live explorer projects each story onto.
- replication.json: the closure fits (runs/replicate/closure-*.json),
  the representation each width sweep chose by validation, and the
  boundary contrasts, beside the paper's numbers.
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


def sweep_table(recs: list, source: str) -> dict:
    """A table of `ret sweep` records: closure, rollout against no change
    at each horizon, each probe, the effective rank and the smallest
    variance."""
    hs = [h["horizon"] for h in recs[0]["closure"]["rollout"]]
    cols = ["closure"]
    for h in hs:
        cols += [f"rollout {h}", f"no change {h}"]
    cols += [f"probe {p['target']}" for p in recs[0]["probes"]]
    cols += ["effective rank", "smallest variance"]
    rows = []
    for x in recs:
        v = [x["closure"]["test"]]
        for h in x["closure"]["rollout"]:
            v += [h["model"], h["no_change"]]
        v += [p["test"] for p in x["probes"]]
        v += [x["collapse"]["effective_rank"], x["collapse"]["min_variance"]]
        rows.append({"name": x["name"], "values": [round(a, 4) for a in v]})
    return {"columns": cols, "rows": rows, "source": source}


def collisions() -> dict:
    """The collision experiment's records (runs/collisions/*.json, from
    `ret sweep experiments/collisions/settings.json`), a table per
    system."""
    out = {}
    for f in sorted((ROOT / "runs" / "collisions").glob("*.json")):
        r = json.loads(f.read_text())
        out[f"collisions-{r['system']}"] = sweep_table(r["records"], f"runs/collisions/{f.name} (ret sweep experiments/collisions/settings.json: Tier B, equal to Tier A's protocol in f64)")
    return out


def mlp_encoder() -> dict:
    """The MLP encoder experiment's records (runs/mlp-encoder/*.json, from
    `ret sweep experiments/mlp-encoder/*.json`), a table per system. On
    the disks and their control the run has the MLP encoder's records
    only; each is placed after the depth-0 encoder's records of the
    same K from runs/collisions (the same settings), with the
    baselines."""
    out = {}
    for f in sorted((ROOT / "runs" / "mlp-encoder").glob("*.json")):
        r = json.loads(f.read_text())
        recs = r["records"]
        source = f"runs/mlp-encoder/{f.name} ({r['settings_file']})"
        old = ROOT / "runs" / "collisions" / f.name
        if not any(x["kind"] == "RET" for x in recs) and old.exists():
            base = json.loads(old.read_text())["records"]
            merged = []
            for x in base:
                merged.append(x)
                last_ret = x["kind"] == "RET" and not any(y["kind"] == "RET" and y["k"] == x["k"] and y["seed"] > x["seed"] for y in base)
                if last_ret:
                    merged += [y for y in recs if y["k"] == x["k"]]
            recs = merged
            source += f" with runs/collisions/{f.name}"
        out[f"mlp-encoder-{r['system']}"] = sweep_table(recs, source + ": Tier B, equal to Tier A's protocol in f64")
    return out


def after_each_k(base: list, recs: list, kind: str) -> list:
    """base with recs placed after its last record of the kind at each
    K, so each K's encoders sit together."""
    out = []
    for x in base:
        out.append(x)
        if x["kind"] == kind and not any(y["kind"] == kind and y["k"] == x["k"] and y["seed"] > x["seed"] for y in base):
            out += [y for y in recs if y["k"] == x["k"]]
    return out


def attention_encoder() -> dict:
    """The attention encoder experiment's records
    (runs/attention-encoder/*.json, from `ret sweep
    experiments/attention-encoder/*.json`), a table per system: its
    records hold the attention encoder only, each placed after the MLP
    encoder's records of the same K, with the depth-0 encoder's and the
    baselines' (runs/mlp-encoder/gas-first.json for the first gas,
    runs/collisions and runs/mlp-encoder for the disks and their
    control; the same settings)."""
    out = {}
    for f in sorted((ROOT / "runs" / "attention-encoder").glob("*.json")):
        r = json.loads(f.read_text())
        load = lambda d: json.loads((ROOT / "runs" / d / f.name).read_text())["records"]
        if f.stem == "gas-first":
            base, others = load("mlp-encoder"), f"runs/mlp-encoder/{f.name}"
        else:
            base = after_each_k(load("collisions"), load("mlp-encoder"), "RET")
            others = f"runs/collisions/{f.name} and runs/mlp-encoder/{f.name}"
        recs = after_each_k(base, r["records"], "RET MLP")
        source = f"runs/attention-encoder/{f.name} ({r['settings_file']}) with {others}: Tier B, equal to Tier A's protocol in f64"
        out[f"attention-encoder-{r['system']}"] = sweep_table(recs, source)
    return out


def probes() -> dict:
    """The validated-probes experiment: the first experiment's probes
    revisited (experiments/gas and chain, probes.out: per target the test
    R^2 with the ridge fixed at 1e-6 and chosen on validation), and a
    table per system and split seed of runs/probes/split*/*.json (from
    `ret sweep experiments/probes/*.json`)."""
    out = {}
    for system, targets in [("gas", ["temperature", "momentum", "wall impulse", "density"]), ("chain", ["mode energies", "total energy", "displacement 1"])]:
        text = (ROOT / "experiments" / system / "baselines" / "probes.out").read_text()
        cols = [f"{t} ({w})" for t in targets for w in ("ridge 1e-6", "chosen ridge")]
        rows = []
        for line in text.splitlines():
            if "   ridges " not in line:
                continue
            head = line.split("   ridges ")[0].split()
            k = len(head) - len(cols)
            rows.append({"name": " ".join(head[:k]), "values": [float(x) for x in head[k:]]})
        out[f"probes-revisited-{system}"] = {"columns": cols, "rows": rows, "source": f"experiments/{system}/probes.xtl (recorded output): every probe of main.xtl and sensitivity.xtl with the ridge fixed at 1e-6, as recorded, and chosen on validation"}
    for f in sorted((ROOT / "runs" / "probes").glob("split*/*.json")):
        r = json.loads(f.read_text())
        split = f.parent.name
        out[f"probes-{r['system']}-{split}"] = sweep_table(r["records"], f"runs/probes/{split}/{f.name} ({r['settings_file']}): Tier B, equal to Tier A's protocol in f64; probes with the ridge chosen on validation")
    return out


def trace_rows(d: Path) -> tuple[dict, list[dict], list[np.ndarray]]:
    """A native trace's metadata, index lines and per-trajectory rows."""
    meta = json.loads((d / "meta.json").read_text())
    index = [json.loads(line) for line in (d / "index.jsonl").read_text().splitlines() if line.strip()]
    shards, rows = {}, []
    for line in index:
        if line["shard"] not in shards:
            shards[line["shard"]] = load_file(str(d / line["shard"]))
        rows.append(shards[line["shard"]][line["tensor"]].astype(np.float64))
    return meta, index, rows


def unit_rows(h: np.ndarray) -> np.ndarray:
    """The paper's boundary metric's view of a story: rows centered on
    their per-feature median, L2-normalized (as its
    pairwise_cosine_similarity; cosines are their products)."""
    c = h - np.median(h, axis=0, keepdims=True)
    return c / np.maximum(np.linalg.norm(c, axis=1, keepdims=True), 1e-8)


# The explorer's sets: (trace, the boundary results' prefix, label).
SETS = [("paper-stories", "", "The paper's stories"), ("planted-scenes", "planted-", "This project's stories")]
# Representations: (name, trace suffix, boundary result suffix, label).
REPS = [("raw", "", "raw", "Raw hidden states (768)"), ("ret", "-pythia160m-l6", "pythia160m-l6", "RET macrostates, depth 1 (128)"),
        ("ret_d0", "-pythia160m-l6-d0", "pythia160m-l6-d0", "RET macrostates, depth 0 (128)")]


# The PCA bases planted() fits, per representation, for site/data/pca.json.
BASES: dict = {}


def planted() -> dict:
    """Every planted-scene story of both sets in every representation
    whose trace and recorded boundary result exist: the median-centered
    cosine similarity (the paper's metric's matrix, BOS dropped), a 2-D
    PCA of the same normalized rows (fitted per representation on every
    story of both sets), and the recorded contrast and drop
    (runs/replicate/boundary-*.json, from `ret boundary`)."""
    tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-160m")
    work = ROOT / "work" / "traces"
    reps, stories = [], []
    for name, suffix, result, label in REPS:
        loaded = []
        for trace, prefix, set_label in SETS:
            d = work / (trace + suffix)
            res = ROOT / "runs" / "replicate" / f"boundary-{prefix}{result}.json"
            if not (d / "meta.json").exists() or not res.exists():
                break
            meta, index, rows = trace_rows(d)
            recorded = {s["id"]: s for s in json.loads(res.read_text())["stories"]}
            loaded.append((trace, set_label, meta, index, rows, recorded, json.loads(res.read_text())["mean_contrast"]))
        if len(loaded) != len(SETS):
            continue
        units = []
        for trace, set_label, meta, index, rows, recorded, _ in loaded:
            for line, h in zip(index, rows):
                bos = (line.get("token_ids") or [None])[0] == 0
                units.append((trace, set_label, line, h[1:] if bos else h, bos, recorded[line["id"]]))
        allu = np.concatenate([unit_rows(u[3]) for u in units])
        mean = allu.mean(0)
        _, _, vt = np.linalg.svd(allu - mean, full_matrices=False)
        reps.append({"name": name, "label": label, "mean_contrast": {sl: mc for _, sl, *_, mc in loaded}})
        BASES[name] = {"label": label, "mean": mean.tolist(), "components": vt[:2].tolist()}
        for k, (trace, set_label, line, h, bos, rec) in enumerate(units):
            u = unit_rows(h)
            if len(stories) < len(units):  # the first representation names the stories
                ids = line["token_ids"][1:] if bos else line["token_ids"]
                stories.append({"set": set_label, "id": line["source"], "tokens": [tok.decode([t]) for t in ids],
                                "boundaries": line["boundaries"], "bos_dropped": bos, "reps": {}})
            stories[k]["reps"][name] = {
                "similarity": np.rint(100 * (u @ u.T)).astype(int).tolist(),
                "pca": np.round((u - mean) @ vt[:2].T, 3).tolist(),
                "contrast": round(rec["contrast"], 4), "drop": round(rec["drop"], 4),
            }
        if name == "raw":
            meta0 = loaded[0][2]
    return {
        "model": meta0.get("model"), "revision": meta0.get("revision"), "layer": meta0.get("layer"),
        "hook": meta0.get("hook"), "precision": meta0.get("precision"),
        "measure": "the paper's boundary contrast (App. H; its code's boundary_contrast, reimplemented and checked against it): per story, the cosine similarity of rows centered on their per-feature median; the mean within-scene similarity minus the mean cross-scene similarity",
        "similarity_scale": "similarity times 100, rounded",
        "reps": reps, "stories": stories,
    }


def training(name: str = "pythia160m-l6", every: int = 5) -> dict:
    """The Pythia run's record (runs/<name>, committed by scripts/train.sh):
    every evaluation, every `every`th step of the log, and a summary."""
    d = ROOT / "runs" / name
    meta = json.loads((d / "meta.json").read_text())
    log = [json.loads(l) for l in (d / "log.jsonl").read_text().splitlines() if l.strip()]
    ev = [json.loads(l) for l in (d / "eval.jsonl").read_text().splitlines() if l.strip()]
    keep = ["step", "loss", "lr", "grad_norm"]
    thinned = [{k: r[k] for k in keep} for r in log if r["step"] % every == 0 or r["step"] == 1]
    last = ev[-1]
    tokens = meta["steps"] * meta["batch"] * meta["seq"]
    summary = [
        ("Model and hook", f"{meta['model']} at revision {meta['revision'][:8]}, {meta['hook']}"),
        ("Encoder; predictor", f"{meta['encoder']}; {meta['predictor']}"),
        ("Steps, batch, tokens", f"{meta['steps']} steps of {meta['batch']} chunks of {meta['seq']} tokens: {tokens:,} tokens, each chunk once"),
        ("Device and precision", f"{meta['device']} (Mac Studio, M1 Ultra); {meta['precision']}"),
        ("Held-out loss, start and end", f"{ev[0]['heldout_loss']:.4f} to {last['heldout_loss']:.4f}"),
        ("Effective rank, start and end", f"{ev[0]['effective_rank']:.1f} to {last['effective_rank']:.1f} (of 128)"),
        ("Time", f"{meta['seconds'] / 3600:.2f} hours: {meta['seconds_per_step_lm']:.2f} s per step for Pythia, {meta['seconds_per_step_ret']:.2f} s for RET"),
        ("Throughput", f"{meta['tokens_per_second']:,.0f} tokens/s, Pythia's forward included"),
        ("GPU memory (Metal, allocated)", f"{meta['peak_allocated_mib']:,.0f} MiB at most"),
    ]
    return {"source": f"runs/{name} (meta.json, log.jsonl, eval.jsonl), written by `ret train`", "log_every": every,
            "log": thinned, "eval": ev, "summary": summary}


# The paper's sweeps (configs/Pythia160M): RET's predictor widths and its
# baselines'.
PAPER_WIDTHS = {"ret": [64, 128, 256, 512], "baseline": [256, 512, 1024, 2048]}
MATCHED = [64, 128, 256, 512]
CLOSURE_SETS = [("pile", "", "The Pile (held-out chunks)"), ("tinystories", "-tinystories", "TinyStories"),
                ("numinamath", "-numinamath", "NuminaMath")]
CLOSURE_REPS = [("ret", "RET, depth 1 (the paper's encoder)", "ret"), ("ret-d0", "RET, depth 0 (linear encoder; this project's ablation)", "ret"),
                ("hpca", "hPCA (128)", "baseline"), ("raw", "Raw hidden states (768)", "baseline")]


def choose(fits: list[dict], widths: list[int]) -> dict | None:
    """Of the fits at `widths`, the one best on validation: its width, its
    validation R^2 (best state and last evaluation) and its test R^2."""
    fs = [f for f in fits if f["width"] in widths]
    if not fs:
        return None
    f = max(fs, key=lambda f: f["best_val_r2"])
    return {"width": f["width"], "val": round(f["best_val_r2"], 4), "val_last": round(f["last_val_r2"], 4), "test": round(f["test_r2"], 4),
            "widths": [g["width"] for g in fs]}


def replication() -> dict:
    """The recorded closure and boundary results (runs/replicate/*.json,
    from `just replicate`) beside the paper's numbers."""
    d = ROOT / "runs" / "replicate"
    closure = []
    for key, suffix, label in CLOSURE_SETS:
        rows = []
        for rep, rlabel, kind in CLOSURE_REPS:
            f = d / f"closure-{rep}{suffix}.json"
            if not f.exists():
                continue
            r = json.loads(f.read_text())
            rows.append({"rep": rep, "label": rlabel, "paper": choose(r["fits"], PAPER_WIDTHS[kind]), "matched": choose(r["fits"], MATCHED),
                         "fits": [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in x.items() if k != "evals"} for x in r["fits"]],
                         "collapse": {k: round(v, 4) for k, v in r["collapse_val"].items()}, "source": f"runs/replicate/{f.name}",
                         "data": r["shapes"]})
        if rows:
            closure.append({"set": key, "label": label, "rows": rows})
    boundary = []
    for prefix, set_label in [("", "The paper's six stories"), ("planted-", "This project's six stories")]:
        for rep, label in [("raw", "Raw hidden states"), ("pythia160m-l6", "RET, depth 1"), ("pythia160m-l6-d0", "RET, depth 0")]:
            f = d / f"boundary-{prefix}{rep}.json"
            if f.exists():
                r = json.loads(f.read_text())
                boundary.append({"set": set_label, "rep": label, "contrast": round(r["mean_contrast"], 4), "drop": round(r["mean_drop"], 4),
                                 "stories": [{"id": s["source"], "contrast": round(s["contrast"], 4)} for s in r["stories"]],
                                 "source": f"runs/replicate/{f.name}"})
    return {
        "paper": {
            "boundary": "RET 0.643 +- 0.026 over the six stories; T-SAE 0.107 +- 0.033 (App. H). Per story (figure captions): abrupt_04 RET 0.66, abrupt_02 0.68, abrupt_03 0.65; raw h on abrupt_03 0.09.",
            "closure": "Four settings (GPT-OSS-20B and Pythia-160M, each on NuminaMath and TinyStories; App. D): RET 0.908, 0.924, 0.979, 0.925; the matched baselines' best 0.716, 0.574, 0.786, 0.705. The paper does not say which setting is which; 0.908 is also the GPT-OSS-20B paper configuration's closure in App. N, so Pythia's are likely two of the other three.",
            "note": "Read from the paper's HTML (v3); the closure values are as summarized in docs/paper-analysis.md, not re-verified against the PDF.",
        },
        "closure": closure, "boundary": boundary,
        "protocol": "docs/experiments.md section 2",
    }


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "experiments.json").write_text(json.dumps(experiments() | collisions() | mlp_encoder() | probes() | attention_encoder(), indent=1) + "\n")
    if (ROOT / "runs" / "pythia160m-l6" / "meta.json").exists():
        (OUT / "training.json").write_text(json.dumps(training(), separators=(",", ":")) + "\n")
    if (ROOT / "runs" / "replicate").exists():
        (OUT / "replication.json").write_text(json.dumps(replication(), indent=1) + "\n")
    p = planted()
    (OUT / "planted.json").write_text(json.dumps(p, separators=(",", ":")) + "\n")
    # The live explorer projects each story's unit rows (median-centered,
    # normalized, BOS dropped) onto these: X_eTaL's own PCA (bl:p_ca) takes
    # 3.4 s natively on the RET rows and far longer on the raw ones.
    (OUT / "pca.json").write_text(json.dumps({
        "what": "2-D PCA of every planted-scene story's rows, median-centered per story and L2-normalized, the BOS dropped; fitted per representation on all twelve stories (numpy SVD, scripts/site_data.py)",
        "bases": BASES}, separators=(",", ":")) + "\n")
    print("site/data: experiments.json, training.json, planted.json (" + "; ".join(f"{r['name']} {r['mean_contrast']}" for r in p["reps"]) + ")")
