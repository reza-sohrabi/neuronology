"""Maps between the residual streams of two models (results/em/QUESTIONS.md, sixth pass).

After Cheng, Liu, Yau and Ré, "Plato's Key" (2026): a rotation and one global scale, fitted
in closed form on the hidden states of two models at the last subject token of facts both
recall, lets the recipient use the donor's state. Here: the fit, the controls, and the
swap test (replace one hidden state of the recipient and read its next token).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from neuronology.model import decoder_layers

GROUPS = ("commonsense", "factual")


# ------------------------------------------------------------------------------- facts


def facts_sha256(root: str | Path) -> str:
    h = hashlib.sha256()
    for g in GROUPS:
        for f in sorted((Path(root) / "data" / g).glob("*.json")):
            h.update(f.name.encode())
            h.update(f.read_bytes())
    return h.hexdigest()


def load_facts(root: str | Path) -> list[dict]:
    """One row per (relation, subject): prompt from the relation's first template, the
    character span of the subject in it, and the answer."""
    rows, seen = [], set()
    for g in GROUPS:
        for f in sorted((Path(root) / "data" / g).glob("*.json")):
            d = json.loads(f.read_text())
            tmpl = d["prompt_templates"][0]
            at = tmpl.index("{}")
            for s in d["samples"]:
                subj, obj = str(s["subject"]).strip(), str(s["object"]).strip()
                if not subj or not obj or (f.stem, subj) in seen:
                    continue
                seen.add((f.stem, subj))
                rows.append(
                    {
                        "rel": f.stem,
                        "subject": subj,
                        "object": obj,
                        "prompt": tmpl.replace("{}", subj, 1),
                        "span": (at, at + len(subj)),
                    }
                )
    return rows


def split_of(subject: str) -> str:
    """Split by subject (the same subject is in one split for every relation): 60/20/20."""
    b = int(hashlib.sha1(subject.encode()).hexdigest(), 16) % 10
    return "train" if b < 6 else "val" if b < 8 else "test"


def last_token_in_span(offsets: Sequence[tuple[int, int]], span: tuple[int, int]) -> int:
    """Index of the last token whose characters overlap `span`."""
    hit = [i for i, (a, b) in enumerate(offsets) if b > a and a < span[1] and b > span[0]]
    if not hit:
        raise ValueError(f"no token overlaps {span}")
    return hit[-1]


@dataclass
class Encoded:
    ids: list[list[int]]  # each starts with the start token
    pos: np.ndarray  # last subject token, index into ids[i]
    ans: np.ndarray  # first token of " " + answer


def encode_facts(tok: Any, facts: list[dict], start_id: int) -> Encoded:
    """Every prompt gets one start token in front (`start_id`), whatever the tokenizer adds
    by default, so no subject sits at the first position of the sequence."""
    ids, pos, ans = [], [], []
    for f in facts:
        e = tok(f["prompt"], add_special_tokens=False, return_offsets_mapping=True)
        ids.append([start_id, *e["input_ids"]])
        pos.append(1 + last_token_in_span(e["offset_mapping"], f["span"]))
        ans.append(tok(" " + f["object"], add_special_tokens=False)["input_ids"][0])
    return Encoded(ids, np.asarray(pos), np.asarray(ans))


def _batches(ids: list[list[int]], bs: int):
    order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
    for s in range(0, len(order), bs):
        yield order[s : s + bs]


def _left_pad(ids: list[list[int]], idx: list[int], pad: int, device) -> tuple:
    n = max(len(ids[i]) for i in idx)
    x = torch.full((len(idx), n), pad, dtype=torch.long)
    m = torch.zeros((len(idx), n), dtype=torch.long)
    shift = []
    for r, i in enumerate(idx):
        k = len(ids[i])
        x[r, n - k :] = torch.tensor(ids[i])
        m[r, n - k :] = 1
        shift.append(n - k)
    return x.to(device), m.to(device), torch.tensor(shift)


# ------------------------------------------------------------------------- model passes


@torch.no_grad()
def keys_and_top1(
    model: nn.Module, enc: Encoded, layers: Sequence[int], pad: int, bs: int = 64
) -> tuple[np.ndarray, np.ndarray]:
    """Residual stream after each block in `layers` at the last subject token
    ([n, len(layers), d], float16) and the model's next token after the prompt."""
    dev = next(model.parameters()).device
    keys, top = None, np.zeros(len(enc.ids), np.int64)
    for idx in _batches(enc.ids, bs):
        x, m, shift = _left_pad(enc.ids, idx, pad, dev)
        out = model(input_ids=x, attention_mask=m, output_hidden_states=True)
        rows = torch.arange(len(idx))
        p = torch.as_tensor(enc.pos[idx]) + shift
        # blocks may sit on different devices: index each state where it is
        k = torch.stack(
            [
                (h := out.hidden_states[ly + 1])[rows.to(h.device), p.to(h.device)].float().cpu()
                for ly in layers
            ],
            1,
        )
        if keys is None:
            keys = np.zeros((len(enc.ids), len(layers), k.shape[-1]), np.float16)
        keys[idx] = k.numpy().astype(np.float16)
        top[idx] = out.logits[:, -1].argmax(-1).cpu().numpy()
    return keys, top


@torch.no_grad()
def swap_top1(
    model: nn.Module,
    enc: Encoded,
    targets: np.ndarray,
    layer: int,
    vecs: torch.Tensor,
    pad: int,
    bs: int = 64,
) -> np.ndarray:
    """Next token of prompt `targets[i]` when the residual stream after block `layer` at
    its last subject token is replaced by `vecs[i]`."""
    dev = next(model.parameters()).device
    ids = [enc.ids[t] for t in targets]
    pos = enc.pos[targets]
    top = np.zeros(len(targets), np.int64)
    state: dict = {}

    def hook(_mod, _inp, out):
        h = out[0] if isinstance(out, tuple) else out
        h = h.clone()
        h[state["rows"].to(h.device), state["p"].to(h.device)] = state["v"].to(h.device, h.dtype)
        return (h, *out[1:]) if isinstance(out, tuple) else h

    handle = decoder_layers(model)[layer].register_forward_hook(hook)
    try:
        for idx in _batches(ids, bs):
            x, m, shift = _left_pad(ids, idx, pad, dev)
            state["rows"] = torch.arange(len(idx))
            state["p"] = torch.as_tensor(pos[idx]) + shift
            state["v"] = vecs[idx]
            top[idx] = model(input_ids=x, attention_mask=m).logits[:, -1].argmax(-1).cpu().numpy()
    finally:
        handle.remove()
    return top


# ---------------------------------------------------------------------------------- map


@dataclass
class Map:
    """z_b = mu_b + s (z_a - mu_a) R^T, with R [d_b, d_a]."""

    R: torch.Tensor
    s: float
    mu_a: torch.Tensor
    mu_b: torch.Tensor

    def __call__(self, za: torch.Tensor) -> torch.Tensor:
        z = za.to(self.R.dtype).to(self.R.device)
        return self.mu_b + self.s * (z - self.mu_a) @ self.R.T

    def direction(self, va: torch.Tensor) -> torch.Tensor:
        """A direction (no mean, no scale) carried from a's space to b's."""
        return va.to(self.R.dtype).to(self.R.device) @ self.R.T


def fit(za: torch.Tensor, zb: torch.Tensor) -> Map:
    """Orthogonal Procrustes with one global scale. `za` [n, d_a], `zb` [n, d_b], paired
    rows. With fewer rows than dimensions the rotation is the thin one: it acts on the span
    of the centred training keys and is zero outside it."""
    if za.device.type == "mps":  # no float64 there
        za, zb = za.cpu(), zb.cpu()
    za, zb = za.double(), zb.double()
    mu_a, mu_b = za.mean(0), zb.mean(0)
    a, b = za - mu_a, zb - mu_b
    qa, ra = torch.linalg.qr(a.T)  # a.T = qa ra, qa [d_a, r]
    qb, rb = torch.linalg.qr(b.T)
    u, sv, vh = torch.linalg.svd(rb @ ra.T, full_matrices=False)  # b.T a = qb (rb ra.T) qa.T
    keep = sv > sv.max() * 1e-10  # centring leaves one empty direction when n <= d
    R = (qb @ u[:, keep]) @ (vh[keep] @ qa.T)
    s = float(torch.linalg.norm(b) / torch.linalg.norm(a))
    return Map(R, s, mu_a, mu_b)


def random_map(m: Map, seed: int) -> Map:
    """Same means and scale, a random semi-orthogonal matrix in place of the rotation."""
    g = torch.Generator().manual_seed(seed)
    d_b, d_a = m.R.shape
    q, _ = torch.linalg.qr(torch.randn(max(d_a, d_b), max(d_a, d_b), generator=g).double())
    return Map(q[:d_b, :d_a].to(m.R.device), m.s, m.mu_a, m.mu_b)


def swap_pairs(rel: Sequence[str], ans: np.ndarray, pool: np.ndarray, seed: int) -> np.ndarray:
    """For each fact in `pool` (source) a target in `pool` with the same relation and a
    different answer token. Rows of [source, target]; sources without a target are left out."""
    rng = np.random.default_rng(seed)
    by_rel: dict[str, list[int]] = {}
    for i in pool.tolist():
        by_rel.setdefault(rel[i], []).append(i)
    out = []
    for i in pool.tolist():
        cand = [j for j in by_rel[rel[i]] if ans[j] != ans[i]]
        if cand:
            out.append((i, cand[int(rng.integers(len(cand)))]))
    return np.asarray(out, np.int64).reshape(-1, 2)


# ---------------------------------------------------------------------- neuron matching


def pole_weights(model_dir: str | Path, flat: np.ndarray, n_neurons: int, adapter: dict | None):
    """Gate row and down column ([k, d] each, float32) of the neurons of the poles `flat`,
    read from a saved checkpoint without loading the model (one layer's matrices at a time);
    with `adapter` (neuronology.em.load_mlp_adapter) the fine-tune's weights."""
    from safetensors import safe_open

    root = Path(model_dir)
    index = root / "model.safetensors.index.json"
    where = json.loads(index.read_text())["weight_map"] if index.exists() else None
    neu = np.asarray(flat) // 2
    gate, down = None, None
    for layer in np.unique(neu // n_neurons).tolist():
        sel = np.flatnonzero(neu // n_neurons == layer)
        n = torch.as_tensor(neu[sel] % n_neurons)
        for proj in ("gate_proj", "down_proj"):
            name = f"model.layers.{layer}.mlp.{proj}.weight"
            with safe_open(root / (where[name] if where else "model.safetensors"), "pt") as f:
                w = f.get_tensor(name).float()
            if adapter is not None and (layer, proj) in adapter:
                A, B, s = adapter[(layer, proj)]
                w = w + s * (B @ A)
            v = w[n] if proj == "gate_proj" else w[:, n].T
            if gate is None:
                gate = np.zeros((len(neu), v.shape[1]), np.float32)
                down = np.zeros_like(gate)
            (gate if proj == "gate_proj" else down)[sel] = v.numpy()
    return gate, down


@torch.no_grad()
def match_poles(
    flat: np.ndarray,
    gate: np.ndarray,
    down: np.ndarray,
    n_layers_a: int,
    n_neurons_a: int,
    R: torch.Tensor,
    model_b: nn.Module,
    window: float = 0.1,
) -> tuple[np.ndarray, np.ndarray]:
    """For each donor pole, in order, the recipient pole whose neuron has the highest
    cos(R gate_a, gate_b) + |cos(R down_a, down_b)| among recipient layers within `window`
    of the same relative depth; the pole side flips when the down cosine is negative. No
    recipient neuron is used twice. Returns flat recipient poles and [k, 2] cosines."""
    layers = decoder_layers(model_b)
    Lb, Nb = len(layers), layers[0].mlp.down_proj.in_features
    dev = layers[0].mlp.down_proj.weight.device
    unit = lambda x: x / x.norm(dim=-1, keepdim=True).clamp(min=1e-12)  # noqa: E731
    Rm = R.float().to(dev)
    g = unit(torch.from_numpy(gate).to(dev) @ Rm.T)
    d = unit(torch.from_numpy(down).to(dev) @ Rm.T)
    wb: dict[int, tuple] = {}
    used = torch.zeros(Lb, Nb, dtype=torch.bool, device=dev)
    out, cos = np.zeros(len(flat), np.int64), np.zeros((len(flat), 2), np.float32)
    depth_b = torch.arange(Lb) / max(Lb - 1, 1)
    for i, f in enumerate(np.asarray(flat).tolist()):
        la, side = (f // 2) // n_neurons_a, f % 2
        gap = (depth_b - la / max(n_layers_a - 1, 1)).abs()
        cand = torch.nonzero(gap <= window + 1e-9).flatten()
        if len(cand) == 0:
            cand = gap.argmin()[None]
        best = (-9.0, 0, 0, 0.0, 0.0)
        for lb in cand.tolist():
            wg, wd = (
                layers[lb].mlp.gate_proj.weight.float(),
                layers[lb].mlp.down_proj.weight.float(),
            )
            if lb not in wb:  # norms only: the matrices themselves would not fit beside the model
                wb[lb] = (wg.norm(dim=1).clamp(min=1e-12), wd.norm(dim=0).clamp(min=1e-12))
            cg, cd = (wg @ g[i]) / wb[lb][0], (d[i] @ wd) / wb[lb][1]
            sc = (cg + cd.abs()).masked_fill(used[lb], -9.0)
            j = int(sc.argmax())
            if float(sc[j]) > best[0]:
                best = (float(sc[j]), lb, j, float(cg[j]), float(cd[j]))
        _, lb, j, cg, cd = best
        used[lb, j] = True
        out[i] = (lb * Nb + j) * 2 + (side if cd >= 0 else 1 - side)
        cos[i] = (cg, cd)
    return out, cos
