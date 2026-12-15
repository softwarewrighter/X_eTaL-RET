#!/usr/bin/env -S uv run python3
"""Supervised RET and the probes from the RET paper's own code (plan R7).

Run from reference/python with `uv run python supervision_fixtures.py`
(or `just supervision-fixtures` from the repository's root). It imports
the reference code from work/ret-reference (the authors' repository at
commit 8eccd28, MIT), never edited, and writes text traces
(docs/trace-format.md) under fixtures/reference/supervision/, the
oracle for Tier A's Supervision and Classify libraries:

- head/: the supervised head (ret/models/supervision.py,
  SupervisionRewardHead: Linear, LayerNorm, GELU, two residual blocks,
  Linear to 1; z_dim 3, hidden 5, 3 layers) in float64 from seed 0, its
  parameters by state_dict name, macrostates z [2, 4, 3], labels y and
  a mask [2, 4]; the head's output, the masked loss
  (ret/losses/supervision.py, supervision_reward_loss) and the gradient
  of every parameter and of z by autograd.
- dom/: the difference-of-means probe
  (evaluation/probing/baselines/dom_probe.py, DOMProbe, binary; it
  computes in float32) fitted on seeded rows: its direction and
  midpoint, its scores and predictions on held-out rows.
- metrics/: compute_metrics (evaluation/probing/evaluation.py) on
  three label and prediction pairs: its balanced accuracy.
- linear/: the logistic-regression probe
  (evaluation/probing/baselines/linear_probe.py, LinearProbe, binary,
  float32) with one batch holding every row (train_batch_size above the
  row count, so the reference's shuffling cannot change a step), 40
  epochs, lr 0.05, l2 1e-3: its weights, its bias, its per-epoch
  training loss and its predicted probabilities on held-out rows.
- padded0/, padded1/: RET's prediction loss on a padded batch, as the
  reference trainer computes it for sequences of natural length
  (ret/training/trainer.py, _compute_ar_loss with an attention mask):
  the tiny encoder (CausalTransformerEncoder, d_h 8, z_dim 4, 2 heads,
  0 or 1 layers) and predictor of make_fixtures.py's depth0/ and
  depth1/, made the same way, a perturbed teacher; three trajectories
  of 6, 4 and 2 valid steps padded with zeros to 6 ([3, 6, 8], the
  mask [3, 6]); the encoder run with the mask, then
  ret/losses/prediction.py's masked_prediction_loss (l1) over the pairs
  whose two steps are valid; the gradient of every parameter.
"""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
REF = ROOT / "work" / "ret-reference"
OUT = ROOT / "fixtures" / "reference" / "supervision"
sys.path.insert(0, str(REF))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from evaluation.probing.baselines.dom_probe import DOMProbe  # noqa: E402
from evaluation.probing.baselines.linear_probe import LinearProbe  # noqa: E402
from evaluation.probing.evaluation import compute_metrics  # noqa: E402
from make_fixtures import COMMIT, write_array, write_meta  # noqa: E402
from ret.config import EncoderConfig, PredictorConfig  # noqa: E402
from ret.losses.prediction import masked_prediction_loss  # noqa: E402
from ret.losses.supervision import supervision_reward_loss  # noqa: E402
from ret.models.encoders import CausalTransformerEncoder  # noqa: E402
from ret.models.predictor import Predictor  # noqa: E402
from ret.models.supervision import SupervisionRewardHead  # noqa: E402


def head() -> None:
    d = OUT / "head"
    torch.manual_seed(0)
    net = SupervisionRewardHead(z_dim=3, hidden_dim=5, num_layers=3).double()
    # Move LayerNorm off its identity so its gradients are checked.
    with torch.no_grad():
        for name, p in net.named_parameters():
            if p.dim() == 1 and ("1.weight" in name or "1.bias" in name):
                p.add_(0.3 * torch.randn_like(p))
    names = [n for n, _ in net.named_parameters()]
    for n, p in net.named_parameters():
        write_array(d / "init" / f"{n}.txt", n, p.detach().numpy())
    g = torch.Generator().manual_seed(1)
    z = torch.randn(2, 4, 3, generator=g, dtype=torch.float64, requires_grad=True)
    y = torch.tensor([[1.0, 0.0, 1.0, 1.0], [0.0, 0.0, 1.0, 0.0]], dtype=torch.float64)
    m = torch.tensor([[1.0, 1.0, 0.0, 1.0], [0.0, 1.0, 1.0, 1.0]], dtype=torch.float64)
    r = net(z).squeeze(-1)
    loss, _ = supervision_reward_loss(r, y, m)
    loss.backward()
    write_array(d / "z.txt", "z", z.detach().numpy())
    write_array(d / "y.txt", "y", y.numpy())
    write_array(d / "mask.txt", "mask", m.numpy())
    write_array(d / "output.txt", "output", r.detach().numpy())
    write_array(d / "loss.txt", "loss", [loss.item()])
    write_array(d / "dz.txt", "dz", z.grad.numpy())
    for n, p in net.named_parameters():
        write_array(d / "grad" / f"{n}.txt", n, p.grad.numpy())
    # No labeled token: the reference's loss is 0.
    empty, _ = supervision_reward_loss(r.detach(), y, torch.zeros_like(m))
    write_array(d / "empty_loss.txt", "empty_loss", [empty.item()])
    write_meta(
        d / "meta.txt",
        [
            ("producer_script", "reference/python/supervision_fixtures.py"),
            ("head", "SupervisionRewardHead(z_dim=3, hidden_dim=5, num_layers=3), float64, torch.manual_seed(0), LayerNorm params + 0.3 randn"),
            ("names", " ".join(names)),
            ("loss", "supervision_reward_loss(r, y, mask)"),
        ],
    )


def rows(seed: int, n: int, shift: float) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.4).astype(int)
    y[0], y[1] = 0, 1
    x = rng.normal(size=(n, 4)) + shift * y[:, None] * np.array([1.0, -0.5, 0.0, 0.25])
    return x, y


def dom() -> None:
    d = OUT / "dom"
    x, y = rows(2, 16, 1.5)
    xt, yt = rows(3, 8, 1.5)
    p = DOMProbe(task_type="binary", device="cpu").fit(x, y)
    write_array(d / "x.txt", "x", x)
    write_array(d / "y.txt", "y", y)
    write_array(d / "x_test.txt", "x_test", xt)
    write_array(d / "w.txt", "w", p._w.numpy())
    write_array(d / "mu.txt", "mu", p._mu.numpy())
    write_array(d / "scores.txt", "scores", p.score(xt))
    write_array(d / "predictions.txt", "predictions", p.predict(xt))
    write_array(d / "y_test.txt", "y_test", yt)
    bacc = compute_metrics(yt, p.predict(xt))["balanced_accuracy"]
    write_array(d / "balanced_accuracy.txt", "balanced_accuracy", [bacc])


def metrics() -> None:
    d = OUT / "metrics"
    cases = [
        ([0, 0, 0, 1, 1, 1, 1, 0], [0, 1, 0, 1, 1, 0, 1, 0]),
        ([1, 1, 1, 1, 1, 1, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1, 1, 1]),
        ([0, 0, 0, 0], [0, 1, 1, 0]),
    ]
    for i, (t, p) in enumerate(cases, 1):
        b = compute_metrics(np.array(t), np.array(p))["balanced_accuracy"]
        write_array(d / f"true{i}.txt", f"true{i}", t)
        write_array(d / f"predicted{i}.txt", f"predicted{i}", p)
        write_array(d / f"balanced_accuracy{i}.txt", f"balanced_accuracy{i}", [b])


def linear() -> None:
    d = OUT / "linear"
    x, y = rows(4, 24, 1.0)
    xt, _ = rows(5, 8, 1.0)
    torch.manual_seed(0)
    p = LinearProbe(task_type="binary", lr=0.05, max_epochs=40, l2=1e-3, device="cpu", train_batch_size=256)
    p.fit(x, y)
    write_array(d / "x.txt", "x", x)
    write_array(d / "y.txt", "y", y)
    write_array(d / "x_test.txt", "x_test", xt)
    write_array(d / "weight.txt", "weight", p._model.weight.detach().numpy().reshape(-1))
    write_array(d / "bias.txt", "bias", p._model.bias.detach().numpy())
    write_array(d / "train_loss.txt", "train_loss", p.history_["train_loss"])
    write_array(d / "probabilities.txt", "probabilities", np.atleast_1d(p.predict_proba(xt)))


def padded(depth: int) -> None:
    import copy
    d = OUT / f"padded{depth}"
    torch.manual_seed(depth)
    enc = CausalTransformerEncoder(8, EncoderConfig(type="transformer", z_dim=4, num_heads=2, num_layers=depth, proj_position="end")).double()
    pred = Predictor(4, PredictorConfig(mode="autonomous", hidden_dim=16, num_layers=2)).double()
    teacher = copy.deepcopy(enc)
    with torch.no_grad():
        for p in teacher.parameters():
            p.add_(0.05 * torch.randn_like(p))
    g = torch.Generator().manual_seed(100 + depth)
    lengths = [6, 4, 2]
    mask = torch.tensor([[1.0 if t < n else 0.0 for t in range(6)] for n in lengths], dtype=torch.float64)
    h = torch.randn(3, 6, 8, dtype=torch.float64, generator=g) * mask[:, :, None]
    am = mask.long()
    z, _ = enc(h, attention_mask=am)
    zb, _ = teacher(h, attention_mask=am)
    pairs = (am[:, :-1] * am[:, 1:]).float()
    loss = masked_prediction_loss(pred(z[:, :-1]), zb[:, 1:].detach(), pairs, "l1")
    loss.backward()
    write_array(d / "hidden.txt", "hidden", h.numpy())
    write_array(d / "valid.txt", "valid", mask.numpy())
    write_array(d / "macrostates.txt", "macrostates", z.detach().numpy())
    for prefix, module in [("encoder", enc), ("predictor", pred)]:
        for n, p in module.named_parameters():
            write_array(d / "model" / f"{prefix}.{n}.txt", f"{prefix}.{n}", p.detach().numpy())
            write_array(d / "grad" / f"{prefix}.{n}.txt", f"{prefix}.{n}", p.grad.numpy())
    for n, p in teacher.named_parameters():
        write_array(d / "teacher" / f"encoder.{n}.txt", f"encoder.{n}", p.detach().numpy())
    write_array(d / "grad" / "loss.txt", "loss", loss.detach().numpy())
    write_meta(d / "meta.txt", [
        ("producer_script", "reference/python/supervision_fixtures.py"),
        ("encoder", f"CausalTransformerEncoder(d_h 8, z_dim 4, num_heads 2, num_layers {depth}, proj_position end), run with attention_mask"),
        ("predictor", "Predictor(z_dim 4, hidden_dim 16, num_layers 2, autonomous)"),
        ("teacher", "the encoder copied, every parameter plus 0.05 standard normal"),
        ("loss", "masked_prediction_loss(predictor(z[:, :-1]), teacher z[:, 1:], mask[:, :-1] * mask[:, 1:], l1)"),
        ("lengths", "6 4 2, padded with zeros to 6"),
        ("seed", f"torch.manual_seed({depth}); hidden states from a generator seeded {100 + depth}"),
        ("precision", "float64"), ("trajectories", "3"), ("steps", "6"), ("hidden_dim", "8"),
    ])
    print(f"padded{depth}: loss {loss.item():.6f}")


def main() -> None:
    torch.set_num_threads(1)
    head()
    dom()
    metrics()
    linear()
    padded(0)
    padded(1)
    write_meta(
        OUT / "meta.txt",
        [
            ("producer_script", "reference/python/supervision_fixtures.py"),
            ("reference_commit", COMMIT),
            ("contents", "head/ dom/ metrics/ linear/ padded0/ padded1/"),
        ],
    )
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
