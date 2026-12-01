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


# ----------------------------------------------------- matching by activity on shared words


def word_index(tok: Any, ids: Sequence[int]) -> list[int]:
    """For each token of a tokenised text, the whitespace-separated word in which it ends
    (the last word started so far; 0 before any word). Works from decoded prefixes, so two
    tokenizers that cut the same text differently give indices into the same words."""
    import re

    out = []
    for i in range(len(ids)):
        s = tok.decode(list(ids[: i + 1]), clean_up_tokenization_spaces=False)
        out.append(max(len(re.findall(r"\S+", s)) - 1, 0))
    return out


def n_words_of(texts: Sequence[str]) -> np.ndarray:
    """Whitespace-separated words per text (the row layout shared by both models)."""
    return np.array([len(t.split()) for t in texts], np.int64)


def _word_batches(prompts, replies, widx, n_words, pad_id: int, bs: int, dev):
    """Right-padded batches of prompt + reply with, per position, the global word row
    (text offset + word index, clamped to the text's `n_words`) or -1 outside the reply."""
    from neuronology.intervene import right_pad

    off = np.concatenate([[0], np.cumsum(n_words)])
    for s in range(0, len(prompts), bs):
        idx = [i for i in range(s, min(s + bs, len(prompts))) if replies[i]]
        if not idx:
            continue
        ids, mask, _ = right_pad([prompts[i] + replies[i] for i in idx], pad_id, dev)
        g = torch.full(ids.shape, -1, dtype=torch.long)
        for j, i in enumerate(idx):
            p = len(prompts[i])
            w = torch.as_tensor(widx[i]).clamp(max=int(n_words[i]) - 1)
            g[j, p : p + len(replies[i])] = int(off[i]) + w
        yield ids, mask, g


def _word_max(v: torch.Tensor, g: torch.Tensor, lo: int, n: int) -> torch.Tensor:
    """Largest value per word: `v` [B, S, C] >= 0, `g` [B, S] global word rows (-1 = none),
    words lo..lo+n-1 -> [n, C]."""
    keep = g >= 0
    rows = (g[keep] - lo).to(v.device)
    out = torch.zeros((n, v.shape[-1]), dtype=v.dtype, device=v.device)
    return out.index_reduce_(0, rows, v[keep.to(v.device)], "amax", include_self=True)


@torch.no_grad()
def word_acts(
    model: nn.Module, prompts, replies, widx, n_words, flat: np.ndarray, pad_id: int, bs: int
) -> np.ndarray:
    """[n_words, len(flat)]: each pole's largest value on each reply word."""
    from neuronology.hooks import intervene

    layers = decoder_layers(model)
    N = layers[0].mlp.down_proj.in_features
    flat = np.asarray(flat)
    fl, fn, fs = flat // 2 // N, flat // 2 % N, flat % 2
    total = int(np.sum(n_words))
    out = np.zeros((total, len(flat)), np.float32)
    dev = layers[0].mlp.down_proj.weight.device
    for ids, mask, g in _word_batches(prompts, replies, widx, n_words, pad_id, bs, dev):
        lo, hi = int(g[g >= 0].min()), int(g.max()) + 1
        part: dict[int, torch.Tensor] = {}

        def stash(layer: int, x: torch.Tensor, part=part) -> torch.Tensor:
            sel = np.nonzero(fl == layer)[0]
            if len(sel):
                v = x[..., torch.as_tensor(fn[sel], device=x.device)].float()
                sign = torch.as_tensor(1 - 2 * fs[sel], device=x.device, dtype=v.dtype)
                part[layer] = (v * sign).clamp(min=0).cpu()
            return x

        with intervene(model, stash):
            model.model(input_ids=ids, attention_mask=mask)
        for layer, v in part.items():
            out[lo:hi, np.nonzero(fl == layer)[0]] = _word_max(v, g, lo, hi - lo).numpy()
    return out


@torch.no_grad()
def word_corr(
    model: nn.Module, prompts, replies, widx, n_words, z: np.ndarray, pad_id: int, bs: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pearson correlation over reply words between the columns of `z` [n_words, K] (values
    from another model on the same words) and every pole of `model`: [L, K, 2N] with pole
    p of neuron j at column 2j + p, and the number of words each pole is non-zero on [L, 2N].
    """
    from neuronology.hooks import intervene

    layers = decoder_layers(model)
    L, N = len(layers), layers[0].mlp.down_proj.in_features
    dev = layers[0].mlp.down_proj.weight.device
    zt = torch.from_numpy(z).double()
    zs = ((zt - zt.mean(0)) / zt.std(0, unbiased=False).clamp(min=1e-12)).float()
    zs[:, zt.std(0, unbiased=False) < 1e-12] = 0.0
    W, K = zs.shape
    C = torch.zeros((L, K, 2 * N), dtype=torch.float32)
    s1 = torch.zeros((L, 2 * N), dtype=torch.float64)
    s2 = torch.zeros((L, 2 * N), dtype=torch.float64)
    nz = torch.zeros((L, 2 * N), dtype=torch.long)
    for ids, mask, g in _word_batches(prompts, replies, widx, n_words, pad_id, bs, dev):
        lo, hi = int(g[g >= 0].min()), int(g.max()) + 1
        zb = zs[lo:hi]

        def stash(layer: int, x: torch.Tensor, g=g, lo=lo, hi=hi, zb=zb) -> torch.Tensor:
            v = x.float()
            a = torch.stack(
                [_word_max(v.clamp(min=0), g, lo, hi - lo),
                 _word_max((-v).clamp(min=0), g, lo, hi - lo)], -1,
            ).reshape(hi - lo, 2 * N)  # fmt: skip
            C[layer] += (zb.to(a.device).T @ a).cpu()
            s1[layer] += a.double().sum(0).cpu()
            s2[layer] += (a.double() ** 2).sum(0).cpu()
            nz[layer] += (a > 0).sum(0).cpu()
            return x

        with intervene(model, stash):
            model.model(input_ids=ids, attention_mask=mask)
    sd = (s2 / W - (s1 / W) ** 2).clamp(min=0).sqrt()
    r = C / W / sd.clamp(min=1e-12).float()[:, None, :]
    r[(sd < 1e-12)[:, None, :].expand_as(r)] = 0.0
    return r, nz


def match_by_corr(
    flat: np.ndarray,
    r: torch.Tensor,
    nz: torch.Tensor,
    n_layers_a: int,
    n_neurons_a: int,
    window: float = 0.1,
    min_count: int = 50,
) -> tuple[np.ndarray, np.ndarray]:
    """For each donor pole (row i of `r` [L, K, 2N] belongs to flat[i]), in order, the
    recipient pole with the highest correlation among layers within `window` of the same
    relative depth and non-zero on at least `min_count` words; no recipient neuron is used
    twice. Returns flat recipient poles and the correlations."""
    Lb, _, N2 = r.shape
    used = torch.zeros((Lb, N2 // 2), dtype=torch.bool)
    ok = nz >= min_count
    depth_b = torch.arange(Lb) / max(Lb - 1, 1)
    out, val = np.zeros(len(flat), np.int64), np.zeros(len(flat), np.float32)
    for i, f in enumerate(np.asarray(flat).tolist()):
        la = (f // 2) // n_neurons_a
        gap = (depth_b - la / max(n_layers_a - 1, 1)).abs()
        cand = torch.nonzero(gap <= window + 1e-9).flatten()
        if len(cand) == 0:
            cand = gap.argmin()[None]
        sc = r[cand, i].clone()  # [c, 2N]
        sc[~ok[cand] | used[cand].repeat_interleave(2, dim=1)] = -9.0
        j = int(sc.argmax())
        lb, col = int(cand[j // N2]), j % N2
        used[lb, col // 2] = True
        out[i], val[i] = lb * N2 + col, float(sc.reshape(-1)[j])
    return out, val


# ----------------------------------------------- maps on reply words (question 14)


@torch.no_grad()
def word_states(
    model: nn.Module, prompts, replies, widx, n_words, layers: Sequence[int], pad_id: int, bs: int
) -> tuple[np.ndarray, np.ndarray]:
    """[len(layers), n_words, d] float16: the residual stream after each given block, averaged
    over the tokens that end in each reply word; and the number of such tokens [n_words]."""
    dev = decoder_layers(model)[0].mlp.down_proj.weight.device
    total = int(np.sum(n_words))
    out = np.zeros((len(layers), total, model.config.hidden_size), np.float16)
    cnt = np.zeros(total, np.int64)
    for ids, mask, g in _word_batches(prompts, replies, widx, n_words, pad_id, bs, dev):
        lo, hi = int(g[g >= 0].min()), int(g.max()) + 1
        hs = model.model(input_ids=ids, attention_mask=mask, output_hidden_states=True)
        keep = g >= 0
        rows = g[keep] - lo
        c = torch.zeros(hi - lo, dtype=torch.float32).index_add_(0, rows, torch.ones(len(rows)))
        cnt[lo:hi] = c.long().numpy()
        for k, lyr in enumerate(layers):
            h = hs.hidden_states[lyr + 1]
            v = h[keep.to(h.device)].float()
            s = torch.zeros((hi - lo, v.shape[-1]), device=v.device).index_add_(
                0, rows.to(v.device), v
            )
            out[k, lo:hi] = (s / c.clamp(min=1).to(v.device)[:, None]).cpu().numpy()
        del hs
    return out, cnt


@dataclass
class PairStats:
    """Means and centred second moments (divided by n) of paired rows x [n, d_a], y [n, d_b]."""

    n: int
    mu_a: torch.Tensor
    mu_b: torch.Tensor
    caa: torch.Tensor
    cbb: torch.Tensor
    cab: torch.Tensor


def pair_stats(x: np.ndarray, y: np.ndarray, device: str = "cpu", chunk: int = 4096) -> PairStats:
    n, da, db = len(x), x.shape[1], y.shape[1]
    kw = {"dtype": torch.float64, "device": device}
    sa, sb = torch.zeros(da, **kw), torch.zeros(db, **kw)
    aa, bb, ab = torch.zeros(da, da, **kw), torch.zeros(db, db, **kw), torch.zeros(da, db, **kw)
    for s in range(0, n, chunk):
        a = torch.as_tensor(np.asarray(x[s : s + chunk], np.float32)).to(**kw)
        b = torch.as_tensor(np.asarray(y[s : s + chunk], np.float32)).to(**kw)
        sa += a.sum(0)
        sb += b.sum(0)
        aa += a.T @ a
        bb += b.T @ b
        ab += a.T @ b
    ma, mb = sa / n, sb / n
    return PairStats(
        n, ma, mb, aa / n - torch.outer(ma, ma), bb / n - torch.outer(mb, mb),
        ab / n - torch.outer(ma, mb),
    )  # fmt: skip


def fit_whitened(st: PairStats, alpha: float, gamma: float = 0.01) -> torch.Tensor:
    """M [d_a, d_b] with (x - mu_a) M ~ (y - mu_b): each cloud's principal directions are
    divided by (variance + gamma * mean variance) ** (alpha / 2), the rotation is solved
    there, and b's spread is restored (Vernij 2026). alpha = 0 is orthogonal Procrustes
    with one scale (the ratio of the two clouds' Frobenius norms), as in `fit`."""
    ea, va = torch.linalg.eigh(st.caa)
    eb, vb = torch.linalg.eigh(st.cbb)
    ea, eb = ea.clamp(min=0), eb.clamp(min=0)
    wa = (ea + gamma * ea.mean()) ** (-alpha / 2)
    wb = (eb + gamma * eb.mean()) ** (-alpha / 2)
    k = (va * wa).T @ st.cab @ (vb * wb)  # whitened cross-covariance [d_a, d_b]
    u, _, vh = torch.linalg.svd(k, full_matrices=False)
    s = torch.sqrt((eb * wb**2).sum() / (ea * wa**2).sum())
    return s * (va * wa) @ (u @ vh) @ (vb / wb).T


def random_rows(d_a: int, d_b: int, seed: int) -> torch.Tensor:
    """[d_a, d_b] slice of a random orthogonal matrix (the control for a map)."""
    g = torch.Generator().manual_seed(seed)
    q, _ = torch.linalg.qr(torch.randn(max(d_a, d_b), max(d_a, d_b), generator=g).double())
    return q[:d_a, :d_b]


def mapped_cosine(
    m: torch.Tensor, st: PairStats, x: np.ndarray, y: np.ndarray, chunk: int = 4096
) -> float:
    """Mean cosine between (x - mu_a) M and (y - mu_b) over paired rows."""
    tot = 0.0
    for s in range(0, len(x), chunk):
        a = torch.as_tensor(np.asarray(x[s : s + chunk], np.float32)).to(m) - st.mu_a
        b = torch.as_tensor(np.asarray(y[s : s + chunk], np.float32)).to(m) - st.mu_b
        tot += float(torch.nn.functional.cosine_similarity(a @ m, b, dim=-1).sum())
    return tot / max(len(x), 1)


def mapped_top1(m: torch.Tensor, st: PairStats, x: np.ndarray, y: np.ndarray) -> float:
    """Share of rows whose mapped state is closer (cosine, after centring) to its own
    partner than to any other row's. Unlike the mean cosine, a map that only lines up one
    dominant direction scores near chance here."""
    a = torch.as_tensor(np.asarray(x, np.float32)).to(m) - st.mu_a
    b = torch.as_tensor(np.asarray(y, np.float32)).to(m) - st.mu_b
    p = torch.nn.functional.normalize(a @ m, dim=-1) @ torch.nn.functional.normalize(b, dim=-1).T
    return float((p.argmax(1) == torch.arange(len(p), device=p.device)).double().mean())


def participation_ratio(c: torch.Tensor) -> float:
    """(sum of variances) ** 2 / sum of squared variances along principal directions: 1 for
    a cloud on one line, d for a round one."""
    return float(torch.trace(c) ** 2 / (c * c).sum())


def linear_cka(st: PairStats) -> float:
    return float((st.cab**2).sum() / torch.sqrt((st.caa**2).sum() * (st.cbb**2).sum()))
