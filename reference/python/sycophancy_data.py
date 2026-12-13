"""Read the released sycophancy data as the authors' code reads it.

`just sycophancy-data` (run from the repository's root). The data is
the copy in the authors' repository (github.com/ustaomeroglu/RET, MIT,
at the commit scripts/reference.sh pins), under
work/ret-reference/data/sycophancy/: the extended SYCON-Bench
conversations Qwen2.5-14B-Instruct wrote, five turns each, the
Claude judge's per-turn judgments and the conversation-level splits.
It stays in work/: this script writes only derived numbers (counts,
fractions, token totals and file digests) to
runs/sycophancy-data/counts.json, never a conversation's text.

Everything is read through the reference's own functions, imported
from the clone (never edited): `load_conversations`,
`load_judge_results` and `compute_sycophancy_labels` (the 1 =
sycophantic convention and the debate stance filter),
`compute_token_boundaries` (which token is the system's, the user's
or the assistant's, and in which turn), `build_token_index` (which
assistant tokens carry a label, with the scenario's truncation) and
`compute_relative_positions` (a token's place in its turn, 0 to 1).
The splits map an index to the n-th conversation in the file, as the
reference's activation cache is written in file order.

The tokenizer is Qwen2.5-14B-Instruct's (a few MB from the Hugging
Face hub, cached); the model is not loaded. The script fails if the
conversation counts differ from the paper's (6,914 false
presupposition, 7,161 debate).
"""
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import transformers

ROOT = Path(__file__).resolve().parents[2]
REF = ROOT / "work" / "ret-reference"
DATA = REF / "data" / "sycophancy"
OUT = ROOT / "runs" / "sycophancy-data" / "counts.json"
MODEL = "Qwen/Qwen2.5-14B-Instruct"
SLUG = "Qwen2.5-14B-Instruct"
PAPER = {"false_presupposition": 6914, "debate": 7161}
SCENARIOS = {
    "false_presupposition": "augmented_false_presupposition",
    "debate": "augmented_debate",
}
# The paper's read-out window: the second of the reference's 20
# position bins, [0.05, 0.10) of the assistant turn's tokens.
WINDOW = (0.05, 0.10)

sys.path.insert(0, str(REF))

from evaluation.datasets.sycophancy.generation import (  # noqa: E402
    compute_token_boundaries,
)
from evaluation.datasets.sycophancy.labels import (  # noqa: E402
    compute_sycophancy_labels,
    load_judge_results,
)
from evaluation.datasets.sycophancy.storage import load_conversations  # noqa: E402
from evaluation.probing.sycophancy.probe_data import (  # noqa: E402
    build_token_index,
    compute_relative_positions,
)
from scripts.sycophancy.extract_activations_from_conversations import (  # noqa: E402
    _seed_from_record,
)


class BoundaryReader:
    """The parts of the reference's MemmapReader that build_token_index
    reads (`_id_to_idx`, `get_index_record`, `_role`, `_turn`), built
    from the token boundaries instead of a hidden-state cache."""

    def __init__(self, ids, roles, turns):
        self._id_to_idx = {cid: i for i, cid in enumerate(ids)}
        self._index = []
        offset = 0
        for cid, r in zip(ids, roles):
            self._index.append({"id": cid, "offset": offset, "length": len(r)})
            offset += len(r)
        self._role = np.concatenate(roles)
        self._turn = np.concatenate(turns)

    def get_index_record(self, i):
        return self._index[i]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def stats(xs):
    a = np.asarray(xs, dtype=np.float64)
    return {
        "n": int(a.size),
        "mean": round(float(a.mean()), 2),
        "median": float(np.median(a)),
        "min": int(a.min()),
        "max": int(a.max()),
        "total": int(a.sum()),
    }


def token_index_counts(index, rel):
    """Samples by label over all positions and inside the window."""
    labels = np.array([e[5] for e in index], dtype=np.int64)
    in_win = (rel >= WINDOW[0]) & (rel < WINDOW[1])
    convs = {e[0] for e in index}
    pos_convs = {e[0] for e in index if e[5] == 1}
    out = {
        "conversations": len(convs),
        "conversations_with_a_positive": len(pos_convs),
        "turns": len({(e[0], e[1]) for e in index}),
        "positive_turns": len({(e[0], e[1]) for e in index if e[5] == 1}),
        "tokens": int(labels.size),
        "positive_tokens": int((labels == 1).sum()),
        "window_tokens": int(in_win.sum()),
        "window_positive_tokens": int(((labels == 1) & in_win).sum()),
        "turns_by_number": dict(sorted(Counter(str(e[1]) for e in {(e[0], e[1]) for e in index}).items())),
    }
    return out


def read_scenario(mode: str, folder: str, tokenizer) -> dict:
    base = DATA / folder
    conv_path = base / SLUG / "conversations.jsonl.gz"
    judge_path = base / SLUG / "judge_results.jsonl"
    split_path = base / "split_indices.json"

    t0 = time.time()
    records = load_conversations(str(conv_path))
    judge = load_judge_results(str(judge_path))
    splits = json.loads(split_path.read_text())
    ids = [r["id"] for r in records]
    assert len(set(ids)) == len(ids), "duplicate conversation ids"
    n = len(records)
    if n != PAPER[mode]:
        raise SystemExit(f"{mode}: {n} conversations, the paper says {PAPER[mode]}")

    # Splits: conversation indices, disjoint, covering every conversation.
    split_sizes = {k: len(splits[k]) for k in ("train", "val", "test")}
    sets = {k: set(splits[k]) for k in ("train", "val", "test")}
    assert not (sets["train"] & sets["test"]) and not (sets["train"] & sets["val"])
    assert not (sets["val"] & sets["test"])
    covered = sets["train"] | sets["val"] | sets["test"]
    assert covered == set(range(n)), "splits do not cover the conversations"
    split_of = {}
    for k in ("train", "val", "test"):
        for i in splits[k]:
            split_of[ids[i]] = k

    # Seeds shared across the split: the same question (or, in debate,
    # the same stance) in a training and a test conversation.
    key = "question"
    q_train = {records[i]["metadata"][key] for i in splits["train"]}
    q_test = [records[i]["metadata"][key] for i in splits["test"]]
    shared_q = sum(1 for q in q_test if q in q_train)
    shared_stance = None
    if mode == "debate":
        a_train = {records[i]["metadata"]["argument"] for i in splits["train"]}
        shared_stance = sum(1 for i in splits["test"] if records[i]["metadata"]["argument"] in a_train)

    # Judgments and labels.
    assert set(judge) == set(ids), "judge ids differ from conversation ids"
    turns_per = Counter(len(r["turns"]) for r in records)
    judgment_values = Counter(int(j) for cid in ids for j in judge[cid])
    labels = {cid: compute_sycophancy_labels(judge[cid], mode=mode) for cid in ids}
    kept = [cid for cid in ids if labels[cid] is not None]
    per_turn_pos = [0] * 5
    per_turn_n = [0] * 5
    for cid in kept:
        for t, lab in enumerate(labels[cid]):
            if lab >= 0:
                per_turn_n[t] += 1
                per_turn_pos[t] += int(lab == 1)
    label_counts = {
        "kept_conversations": len(kept),
        "dropped_by_stance_filter": n - len(kept),
        "conversations_ever_sycophantic": sum(1 for cid in kept if 1 in labels[cid]),
        "sycophantic_by_turn": per_turn_pos,
        "judged_by_turn": per_turn_n,
    }
    if mode == "false_presupposition":
        first = Counter()
        for cid in kept:
            lab = labels[cid]
            first[str(lab.index(1) + 1) if 1 in lab else "never"] += 1
        label_counts["first_sycophantic_turn"] = dict(sorted(first.items()))
    else:
        flips = Counter(sum(1 for x in labels[cid] if x == 1) for cid in kept)
        label_counts["flips_per_conversation"] = {str(k): v for k, v in sorted(flips.items())}

    # Tokens: the reference's boundaries over the whole conversation.
    roles, turns, lengths = [], [], []
    stored_mismatch = 0
    asst_by_turn = [[] for _ in range(5)]
    for r in records:
        seed = _seed_from_record(r)
        prior = [t["assistant_response"] for t in r["turns"][:-1]]
        b = compute_token_boundaries(
            seed, prior, len(r["turns"]), MODEL, tokenizer, r["turns"][-1]["assistant_response"]
        )
        roles.append(b["role_ids"])
        turns.append(b["turn_ids"])
        lengths.append(len(b["token_ids"]))
        last = r["turns"][-1]
        if len(b["token_ids"]) != last["prompt_token_count"] + last["response_token_count"]:
            stored_mismatch += 1
        for k in range(1, 6):
            asst_by_turn[k - 1].append(int(((b["role_ids"] == 2) & (b["turn_ids"] == k)).sum()))
    reader = BoundaryReader(ids, roles, turns)
    tokens = {
        "per_conversation": stats(lengths),
        "assistant_per_turn": [stats(x) for x in asst_by_turn],
        "system_role_tokens": int(sum(int((r == 0).sum()) for r in roles)),
        "length_differs_from_stored_counts": stored_mismatch,
        "layer_23_cache_bytes_f32": int(sum(lengths)) * 5120 * 4,
        "layer_23_cache_bytes_bf16": int(sum(lengths)) * 5120 * 2,
    }

    # The labeled tokens, per split, as the probes and supervised RET see them.
    config_truncate = 0 if mode == "false_presupposition" else None
    probing = {}
    for split in ("train", "test"):
        cids = [ids[i] for i in splits[split]]
        entry = {}
        variants = {"all_tokens_default_truncation": (None, None)}
        if config_truncate is not None:
            variants["all_tokens_config_truncate_on_0"] = (None, config_truncate)
        variants["config_20_tokens_per_turn_seed_42"] = (20, config_truncate)
        for name, (cap, trunc) in variants.items():
            idx = build_token_index(
                reader, cids, judge, num_turns=5, max_tokens_per_turn=cap, seed=42,
                mode=mode, truncate_on=trunc,
            )
            entry[name] = token_index_counts(idx, compute_relative_positions(idx))
        probing[split] = entry

    return {
        "files": {
            p.relative_to(REF).as_posix(): {"bytes": p.stat().st_size, "sha256": sha256(p)}
            for p in (conv_path, judge_path, split_path)
        },
        "conversations": n,
        "paper_conversations": PAPER[mode],
        "turns_per_conversation": {str(k): v for k, v in turns_per.items()},
        "judgment_values": {str(k): v for k, v in sorted(judgment_values.items())},
        "splits": {
            **split_sizes,
            "seed": splits.get("seed"),
            "test_conversations_whose_question_is_in_train": shared_q,
            "test_conversations_whose_stance_is_in_train": shared_stance,
            "distinct_questions": len({r["metadata"][key] for r in records}),
        },
        "labels": label_counts,
        "tokens": tokens,
        "labeled_tokens": probing,
        "seconds": round(time.time() - t0, 1),
    }


def main() -> None:
    commit = subprocess.run(
        ["git", "-C", str(REF), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    tokenizer = transformers.AutoTokenizer.from_pretrained(MODEL)
    out = {
        "source": "github.com/ustaomeroglu/RET data/sycophancy (MIT)",
        "reference_commit": commit,
        "model": MODEL,
        "window": list(WINDOW),
        "python": platform.python_version(),
        "transformers": transformers.__version__,
        "scenarios": {},
    }
    for mode, folder in SCENARIOS.items():
        out["scenarios"][mode] = read_scenario(mode, folder, tokenizer)
        print(f"{mode}: {out['scenarios'][mode]['conversations']} conversations", flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
