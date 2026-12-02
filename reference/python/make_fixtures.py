#!/usr/bin/env -S uv run python3
"""Fixtures from the RET paper's own code (plan R7): Tier B's second oracle.

Run from reference/python with `uv run python make_fixtures.py` (or
`just reference-fixtures` from the repository's root). It imports the
reference code from work/ret-reference (scripts/reference.sh: the
authors' repository at commit 8eccd28, MIT), not installed and never
edited, and writes text traces (docs/trace-format.md) under
fixtures/reference/:

- pythia/: Pythia-160M's hidden states at the paper's layer (the
  reference extractor's hook on layers[6], float32 and float16) for two
  short committed texts, with their token ids; and which of
  transformers' output_hidden_states entries the hook equals.
- boundary/: the planted-boundary metric (App. H) on seeded rows in
  three scenes: the reference's own pairwise_cosine_similarity
  (scripts/embedding_analysis/event_structure.py), boundary_contrast,
  boundary_sharpness and _mean_offdiag
  (event_boundary_structure.py), taken from their source with `ast`
  and run alone (the scripts import umap, matplotlib and scipy, which
  this environment does not install).
- depth0/, depth1/: a tiny encoder (the reference CausalTransformerEncoder
  with 0 and 1 layers) and predictor (the reference Predictor) in
  float64 from a fixed seed, a perturbed copy as the teacher, random
  hidden states; the macrostates, the reference L1 loss and the gradient
  of every parameter.
"""
import copy
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch
import transformers

ROOT = Path(__file__).resolve().parents[2]
REF = ROOT / "work" / "ret-reference"
OUT = ROOT / "fixtures" / "reference"
COMMIT = "8eccd28bb3d4821dce08ff3899080ff73668bbb5"
sys.path.insert(0, str(REF))

from ret.config import EncoderConfig, LLMConfig, PredictorConfig  # noqa: E402
from ret.extraction.hooks import HiddenStateExtractor  # noqa: E402
from ret.losses.prediction import l1_prediction_loss  # noqa: E402
from ret.models.encoders import CausalTransformerEncoder  # noqa: E402
from ret.models.predictor import Predictor  # noqa: E402

TEXTS = [
    "The river ran past the old mill, where the wheel had not turned for years. "
    "Children came every summer to throw stones into the water and count the rings.",
    "To add the numbers from one to eleven, pair the first with the last: one and "
    "eleven make twelve, two and ten make twelve, and so on, five pairs and a six.",
]
TOKENS = 24


def number(x: float) -> str:
    """The shortest decimal that reads back as x, without an exponent (as X_eTaL's f_ormat)."""
    return np.format_float_positional(float(x), unique=True, trim="-")


def write_array(path: Path, name: str, a) -> None:
    a = np.asarray(a, dtype=np.float64)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = a.reshape(-1, a.shape[-1]) if a.ndim >= 2 else a.reshape(1, -1)
    body = "\n".join(" ".join(number(x) for x in row) for row in rows)
    shape = " ".join(str(n) for n in a.shape)
    path.write_text(f"ret-trace-array 1\nname {name}\nshape {shape}\ndata\n{body}\n")


def write_meta(path: Path, pairs: list[tuple[str, str]]) -> None:
    base = [
        ("format", "ret-trace-text 1"),
        ("producer", "X_eTaL-RET reference/python/make_fixtures.py"),
        ("reference", f"github.com/ustaomeroglu/RET at {COMMIT}"),
        ("python", platform.python_version()),
        ("torch", torch.__version__),
        ("transformers", transformers.__version__),
        ("numpy", np.__version__),
    ]
    path.write_text("ret-trace-meta 1\n" + "".join(f"{k} {v}\n" for k, v in base + pairs))


def hub_revision(model: str) -> str:
    """The Hugging Face commit of a cached model (its refs/main)."""
    from huggingface_hub.constants import HF_HUB_CACHE

    ref = Path(HF_HUB_CACHE) / ("models--" + model.replace("/", "--")) / "refs" / "main"
    return ref.read_text().strip() if ref.exists() else "unknown"


def pythia() -> None:
    out = OUT / "pythia"
    t0 = time.time()
    hs = {}
    for dtype in ["float32", "float16"]:
        ex = HiddenStateExtractor(LLMConfig(name="EleutherAI/pythia-160m", layer_index=6, dtype=dtype), device="cpu")
        ids = torch.stack([ex.tokenizer(t, return_tensors="pt").input_ids[0, :TOKENS] for t in TEXTS])
        hs[dtype] = ex.extract(ids).double().numpy()
        if dtype == "float32":
            ex.cleanup()
            full = ex.model(input_ids=ids, output_hidden_states=True).hidden_states
            diffs = [float((f.double() - torch.from_numpy(hs[dtype])).abs().max()) for f in full]
            best = int(np.argmin(diffs))
            token_ids = ids.numpy()
            revision = hub_revision("EleutherAI/pythia-160m")
    seconds = time.time() - t0
    write_array(out / "hidden.txt", "hidden", hs["float32"])
    write_array(out / "hidden_float16.txt", "hidden_float16", hs["float16"])
    write_array(out / "token_ids.txt", "token_ids", token_ids)
    write_meta(out / "meta.txt", [
        ("model", "EleutherAI/pythia-160m"), ("revision", revision),
        ("layer", "6"), ("hook", "forward hook on gpt_neox.layers[6], its output's first element (the reference HiddenStateExtractor)"),
        ("hook_equals", f"output_hidden_states[{best}] (max difference {diffs[best]:.3g}; embeddings are entry 0)"),
        ("precision", "hidden float32; hidden_float16 from the model loaded in float16 (the paper's config)"),
        ("texts", "two committed sentences in reference/python/make_fixtures.py, first 24 tokens each"),
        ("trajectories", "2"), ("steps", str(TOKENS)), ("hidden_dim", "768"),
        ("float16_difference", f"largest |float16 - float32| {np.abs(hs['float16'] - hs['float32']).max():.3g}, {np.abs(hs['float16'] - hs['float32']).max() / np.abs(hs['float32']).max():.3g} of the largest |value|"),
        ("seconds", f"{seconds:.1f} (both precisions, CPU, including loading)"),
    ])
    print(f"pythia: hook equals hidden_states[{best}] (difference {diffs[best]:.3g}); float16 vs float32 max {np.abs(hs['float16'] - hs['float32']).max():.3g}; {seconds:.1f} s")


def tiny(depth: int) -> None:
    out = OUT / f"depth{depth}"
    torch.manual_seed(depth)
    enc = CausalTransformerEncoder(8, EncoderConfig(type="transformer", z_dim=4, num_heads=2, num_layers=depth, proj_position="end")).double()
    pred = Predictor(4, PredictorConfig(mode="autonomous", hidden_dim=16, num_layers=2)).double()
    teacher = copy.deepcopy(enc)
    with torch.no_grad():
        for p in teacher.parameters():
            p.add_(0.05 * torch.randn_like(p))
    h = torch.randn(2, 6, 8, dtype=torch.float64)
    z, _ = enc(h)
    zb, _ = teacher(h)
    loss = l1_prediction_loss(pred(z[:, :-1]), zb[:, 1:].detach())
    loss.backward()
    write_array(out / "hidden.txt", "hidden", h.numpy())
    write_array(out / "macrostates.txt", "macrostates", z.detach().numpy())
    write_array(out / "teacher_macrostates.txt", "teacher_macrostates", zb.detach().numpy())
    for prefix, module in [("encoder", enc), ("predictor", pred)]:
        for n, p in module.named_parameters():
            write_array(out / "model" / f"{prefix}.{n}.txt", f"{prefix}.{n}", p.detach().numpy())
            write_array(out / "grad" / f"{prefix}.{n}.txt", f"{prefix}.{n}", p.grad.numpy())
    for n, p in teacher.named_parameters():
        write_array(out / "teacher" / f"encoder.{n}.txt", f"encoder.{n}", p.detach().numpy())
    write_array(out / "grad" / "loss.txt", "loss", loss.detach().numpy())
    write_meta(out / "meta.txt", [
        ("encoder", f"CausalTransformerEncoder(d_h 8, z_dim 4, num_heads 2, num_layers {depth}, proj_position end)"),
        ("predictor", "Predictor(z_dim 4, hidden_dim 16, num_layers 2, autonomous)"),
        ("teacher", "the encoder copied, every parameter plus 0.05 standard normal"),
        ("loss", "ret.losses.prediction.l1_prediction_loss(predictor(z[:, :-1]), teacher z[:, 1:])"),
        ("seed", f"torch.manual_seed({depth})"), ("precision", "float64"),
        ("trajectories", "2"), ("steps", "6"), ("hidden_dim", "8"),
    ])
    print(f"depth{depth}: loss {loss.item():.6f}, {sum(p.numel() for p in enc.parameters())} encoder parameters")


def reference_functions(path: Path, names: list[str]) -> dict:
    """The named top-level functions of a reference script, unchanged, run alone."""
    import ast
    tree = ast.parse(path.read_text())
    body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    if len(body) != len(names):
        sys.exit(f"{path}: found {[n.name for n in body]} of {names}")
    scope = {"np": np, "torch": torch}
    exec(compile(ast.Module(body=body, type_ignores=[]), str(path), "exec"), scope)
    return scope


def boundary() -> None:
    d = REF / "scripts" / "embedding_analysis"
    f = reference_functions(d / "event_structure.py", ["pairwise_cosine_similarity"])
    f.update(reference_functions(d / "event_boundary_structure.py", ["boundary_contrast", "boundary_sharpness", "_mean_offdiag"]))
    g = np.random.default_rng(7)
    ends = [9, 17, 24]  # the reference's cumulative scene ends
    centers = g.normal(size=(3, 5)) * 2.0
    scene = np.repeat(np.arange(3), np.diff([0] + ends))
    h = centers[scene] + g.normal(size=(24, 5)) + 3.0  # a common offset, removed by the median
    h[4] *= 20.0  # one very large row, as a massive activation
    sim = f["pairwise_cosine_similarity"](h)
    c = f["boundary_contrast"](sim, ends)
    s = f["boundary_sharpness"](sim, ends)
    out = OUT / "boundary"
    write_array(out / "rows.txt", "rows", h)
    write_array(out / "similarity.txt", "similarity", sim)
    write_array(out / "metric.txt", "metric", [c["within_event_mean"], c["cross_event_mean"], c["contrast"], s["within_step"], s["cross_step"], s["drop"]])
    write_array(out / "ends.txt", "ends", ends)
    (out / "README.md").write_text(
        "# boundary\n\nThe reference's planted-boundary metric on seeded rows (make_fixtures.py,\n"
        "`boundary`): rows.txt (24 x 5, three scenes ending at ends.txt), similarity.txt\n"
        "(median-centered cosine), metric.txt (within, cross, contrast, within_step,\n"
        "cross_step, drop).\n")
    print(f"boundary: contrast {c['contrast']:.6f}, drop {s['drop']:.6f}")


if __name__ == "__main__":
    want = sys.argv[1:] or ["tiny", "pythia", "boundary"]
    if "tiny" in want:
        tiny(0)
        tiny(1)
    if "pythia" in want:
        pythia()
    if "boundary" in want:
        boundary()
