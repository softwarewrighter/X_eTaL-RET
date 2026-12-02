#!/usr/bin/env -S uv run python3
"""Token sequences for capture (Saga 2 step 5), tokenized as the RET
reference code tokenizes (Pythia's tokenizer, no special tokens).

Run from reference/python with `uv run python prepare_data.py` (or
`just prepare-data`). Writes work/data/<set>/tokens.jsonl (gitignored:
the data is not redistributed) and data/manifests/<set>.json (committed:
source, license, counts, the tokens file's SHA-256):

- pile-train, pile-heldout: the uncopyrighted Pile (the paper's Pythia
  training data, monology/pile-uncopyrighted), read from the start of
  its first shard (an HTTP range, decompressed as a stream), documents
  concatenated without separators and cut into 512-token chunks, as the
  reference's chunked mode does; the held-out chunks come from documents
  after the training ones. The reference shuffles its stream (a buffer
  of 10,000, seed 42); this takes documents in file order.
- tinystories: the first stories of roneneldan/TinyStories' validation
  file, one sequence each (unequal lengths, at most 512 tokens).
- numinamath: the problems and solutions of AI-MO/NuminaMath-CoT's test
  split, one sequence each (at most 512 tokens).
- planted-scenes: data/prompts/planted_scenes.json, the scenes joined
  by a space, with each scene's first token position.
- pile-run (only when named: `prepare_data.py pile-run`): the Pythia
  run's 192,000 training chunks (3,000 steps of 64, each used once) and
  500 held-out chunks, streamed from the same shard, stored as uint16
  token ids (work/data/pile-run/*.u16).

With set names as arguments only those sets are made; with none, every
set but pile-run.
"""
import array
import hashlib
import io
import json
import sys
from pathlib import Path

import pyarrow.parquet as pq
import requests
import zstandard
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / "work" / "data"
MANIFESTS = ROOT / "data" / "manifests"
HF = "https://huggingface.co/datasets"
CHUNK = 512
SOURCES = {
    "pile": (f"{HF}/monology/pile-uncopyrighted/resolve/main/train/00.jsonl.zst", "other (the Pile with copyrighted subsets removed; see the dataset card)"),
    "tinystories": (f"{HF}/roneneldan/TinyStories/resolve/main/TinyStories-valid.txt", "CDLA-Sharing-1.0"),
    "numinamath": (f"{HF}/AI-MO/NuminaMath-CoT/resolve/main/data/test-00000-of-00001.parquet", "Apache-2.0"),
}


def tokenizer():
    return AutoTokenizer.from_pretrained("EleutherAI/pythia-160m")


def write(name: str, rows: list[dict], manifest: dict) -> None:
    out = WORK / name / "tokens.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(r) + "\n" for r in rows)
    out.write_text(text)
    manifest.update({
        "set": name, "sequences": len(rows), "tokens": sum(len(r["token_ids"]) for r in rows),
        "tokens_file": f"work/data/{name}/tokens.jsonl", "tokens_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "tokenizer": "EleutherAI/pythia-160m (add_special_tokens false)", "producer": "reference/python/prepare_data.py",
    })
    MANIFESTS.mkdir(parents=True, exist_ok=True)
    (MANIFESTS / f"{name}.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"{name}: {len(rows)} sequences, {manifest['tokens']} tokens")


def pile(tok, train_chunks: int, heldout_chunks: int, range_mb: int) -> None:
    url, lic = SOURCES["pile"]
    r = requests.get(url, headers={"Range": f"bytes=0-{range_mb * 2**20 - 1}"}, timeout=600)
    r.raise_for_status()
    reader = zstandard.ZstdDecompressor().stream_reader(io.BytesIO(r.content), read_across_frames=True)
    lines = io.TextIOWrapper(reader, encoding="utf-8", errors="replace")
    buf: list[int] = []
    chunks: list[dict] = []
    docs = 0
    try:
        for line in lines:
            try:
                text = json.loads(line)["text"]
            except (json.JSONDecodeError, KeyError):
                break  # the range ends inside a line
            if not text.strip():
                continue
            docs += 1
            buf.extend(tok.encode(text, add_special_tokens=False))
            while len(buf) >= CHUNK:
                chunks.append({"id": len(chunks) + 1, "source": f"pile doc<={docs}", "token_ids": buf[:CHUNK]})
                buf = buf[CHUNK:]
            if len(chunks) >= train_chunks + heldout_chunks:
                break
    except zstandard.ZstdError:
        pass  # the range ends inside a frame
    if len(chunks) < train_chunks + heldout_chunks:
        sys.exit(f"pile: only {len(chunks)} chunks in the first {range_mb} MiB; raise the range")
    base = {"source": url, "license": lic, "range_bytes": f"0-{range_mb * 2**20 - 1}", "chunk_length": CHUNK,
            "order": "file order (the reference shuffles a stream: buffer 10,000, seed 42)", "documents_read": docs}
    write("pile-train", chunks[:train_chunks], dict(base, part=f"chunks 1 to {train_chunks}"))
    held = [dict(c, id=i + 1) for i, c in enumerate(chunks[train_chunks:train_chunks + heldout_chunks])]
    write("pile-heldout", held, dict(base, part=f"the next {heldout_chunks} chunks"))


def tinystories(tok, n: int) -> None:
    url, lic = SOURCES["tinystories"]
    text = requests.get(url, timeout=600).text
    stories = [s.strip() for s in text.split("<|endoftext|>") if s.strip()][:n]
    rows = [{"id": i + 1, "source": f"story {i + 1}", "token_ids": tok.encode(s, add_special_tokens=False)[:CHUNK]} for i, s in enumerate(stories)]
    write("tinystories", rows, {"source": url, "license": lic, "part": f"the first {n} stories, each truncated to {CHUNK} tokens"})


def numinamath(tok) -> None:
    url, lic = SOURCES["numinamath"]
    table = pq.read_table(io.BytesIO(requests.get(url, timeout=600).content)).to_pylist()
    rows = [{"id": i + 1, "source": f"test {i + 1} ({r.get('source', '')})",
             "token_ids": tok.encode(f"{r['problem']}\n\n{r['solution']}", add_special_tokens=False)[:CHUNK]} for i, r in enumerate(table)]
    write("numinamath", rows, {"source": url, "license": lic, "part": f"the test split, problem then solution, each truncated to {CHUNK} tokens"})


def planted(tok) -> None:
    d = json.loads((ROOT / "data" / "prompts" / "planted_scenes.json").read_text())
    rows = []
    for i, p in enumerate(d["prompts"]):
        ids: list[int] = []
        starts = []
        for k, scene in enumerate(p["scenes"]):
            starts.append(len(ids))
            ids.extend(tok.encode((" " if k else "") + scene, add_special_tokens=False))
        rows.append({"id": i + 1, "source": p["id"], "token_ids": ids, "boundaries": starts})
    write("planted-scenes", rows, {"source": "data/prompts/planted_scenes.json", "license": "MIT (this repository)", "part": "every prompt; boundaries are each scene's first token"})



def pile_run(tok, train_chunks: int, heldout_chunks: int) -> None:
    """The Pythia run's data (gpu-training): the paper's 3,000 steps of 64
    chunks, each chunk used once, and 500 held-out chunks (the config's
    val_chunks) from the documents after them; streamed from the start
    of the uncopyrighted Pile's first shard. Stored as little-endian
    uint16 token ids (Pythia's vocabulary is under 65,536), 512 per
    chunk, in work/data/pile-run/{train,heldout}.u16."""
    url, lic = SOURCES["pile"]
    want = (train_chunks + heldout_chunks) * CHUNK
    ids = array.array("H")
    docs = 0
    with requests.get(url, stream=True, timeout=600) as r:
        r.raise_for_status()
        reader = zstandard.ZstdDecompressor().stream_reader(r.raw, read_across_frames=True)
        lines = io.TextIOWrapper(reader, encoding="utf-8", errors="replace")
        texts: list[str] = []
        for line in lines:
            text = json.loads(line)["text"]
            if not text.strip():
                continue
            texts.append(text)
            if len(texts) == 256:
                docs += len(texts)
                for e in tok(texts, add_special_tokens=False)["input_ids"]:
                    ids.extend(e)
                texts = []
                print(f"pile-run: {docs} documents, {len(ids) // CHUNK} chunks", file=sys.stderr, flush=True)
                if len(ids) >= want:
                    break
    if len(ids) < want:
        sys.exit(f"pile-run: only {len(ids) // CHUNK} chunks")
    if sys.byteorder != "little":
        ids.byteswap()
    out = WORK / "pile-run"
    out.mkdir(parents=True, exist_ok=True)
    n = train_chunks * CHUNK
    parts = {"train": ids[:n], "heldout": ids[n:want]}
    files = {}
    for name, a in parts.items():
        b = a.tobytes()
        (out / f"{name}.u16").write_bytes(b)
        files[name] = {"file": f"work/data/pile-run/{name}.u16", "chunks": len(a) // CHUNK, "tokens": len(a), "sha256": hashlib.sha256(b).hexdigest()}
    manifest = {
        "set": "pile-run", "source": url, "license": lic, "chunk_length": CHUNK, "documents_read": docs,
        "order": "file order, documents concatenated without separators (the reference shuffles a stream: buffer 10,000, seed 42)",
        "format": "little-endian uint16 token ids, chunk after chunk", "train": files["train"], "heldout": files["heldout"],
        "part": f"the first {train_chunks} chunks for training (3,000 steps of 64, each once), the next {heldout_chunks} held out",
        "tokenizer": "EleutherAI/pythia-160m (add_special_tokens false)", "producer": "reference/python/prepare_data.py pile-run",
    }
    (MANIFESTS / "pile-run.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"pile-run: {files['train']['chunks']} training and {files['heldout']['chunks']} held-out chunks from {docs} documents")


if __name__ == "__main__":
    t = tokenizer()
    sets = sys.argv[1:] or ["planted", "numinamath", "tinystories", "pile"]
    if "planted" in sets:
        planted(t)
    if "numinamath" in sets:
        numinamath(t)
    if "tinystories" in sets:
        tinystories(t, 200)
    if "pile" in sets:
        pile(t, train_chunks=2000, heldout_chunks=500, range_mb=64)
    if "pile-run" in sets:
        pile_run(t, train_chunks=192_000, heldout_chunks=500)
