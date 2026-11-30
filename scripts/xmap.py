"""Cross-model map, stage 1 (results/em/QUESTIONS.md, sixth pass, question 10): does a
rotation and one scale fitted on facts let the recipient model use the donor's hidden state,
for the two base models and for a pair of their fine-tunes?

Per model (artifacts/xmap/<name>/): the residual stream at the last subject token of every
fact at a grid of layers (keys.npy) and the model's next token (top1.npy). Then, with the
recipient loaded: fit on train facts at every layer pair, pick the pair by validation
transfer accuracy, report test accuracy with the model's own state as reference and two
controls. Results: results/em/xmap/<out>.json; maps for later stages: artifacts/xmap/maps/.
"""

from __future__ import annotations

import gc
import io
import os
import tarfile
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch

from neuronology import xmap
from neuronology.runinfo import artifacts_dir, provenance, results_dir, write_json
from scripts._common import load_lm, log, model_source, parse


def fetch_facts(fc: dict) -> Path:
    if fc.get("root"):
        return Path(fc["root"])
    root = artifacts_dir("xmap", "relations", fc["commit"])
    if not (root / "data").exists():
        url = f"https://codeload.github.com/{fc['repo']}/tar.gz/{fc['commit']}"
        with urllib.request.urlopen(url, timeout=120) as r:
            buf = io.BytesIO(r.read())
        with tarfile.open(fileobj=buf, mode="r:gz") as t:
            for m in t.getmembers():
                parts = Path(m.name).parts[1:]
                if (
                    m.isfile()
                    and len(parts) == 3
                    and parts[0] == "data"
                    and parts[1] in xmap.GROUPS
                ):
                    dest = root.joinpath(*parts)
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_bytes(t.extractfile(m).read())
    got = xmap.facts_sha256(root)
    if fc.get("sha256") and got != fc["sha256"]:
        raise RuntimeError(f"facts sha256 {got} != {fc['sha256']}")
    return root


def tokenizer_of(mc: dict):
    from transformers import AutoTokenizer

    from neuronology.model import REVISIONS, hub_cache_dir

    src = model_source(mc)
    rev = REVISIONS.get(mc["id"]) if src == mc["id"] else None
    return AutoTokenizer.from_pretrained(src, revision=rev, cache_dir=hub_cache_dir(mc["id"]))


def free(lm) -> None:
    del lm
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def acc(top: np.ndarray, want: np.ndarray) -> dict:
    return {"hit": int((top == want).sum()), "n": int(len(want))}


def rate(a: dict) -> float:
    return a["hit"] / max(a["n"], 1)


class Run:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.facts = xmap.load_facts(fetch_facts(cfg["facts"]))
        if cfg.get("limit"):
            self.facts = self.facts[:: max(1, len(self.facts) // int(cfg["limit"]))]
        self.rel = [f["rel"] for f in self.facts]
        self.split = np.asarray([xmap.split_of(f["subject"]) for f in self.facts])
        self.enc, self.pad = {}, {}
        for name, mc in cfg["models"].items():
            tok = tokenizer_of(mc)
            sid = tok.convert_tokens_to_ids(mc["start"])
            if sid is None or sid < 0 or sid == tok.unk_token_id:
                raise ValueError(f"{name}: start token {mc['start']!r} not in the vocabulary")
            self.enc[name], self.pad[name] = xmap.encode_facts(tok, self.facts, sid), sid
        log(f"{len(self.facts)} facts, {len(set(self.rel))} relations; tokenised for all models")
        self.keys, self.top = {}, {}

    def layers(self, name: str) -> list[int]:
        return list(self.cfg["models"][name]["layers"])

    def load(self, name: str):
        mc = self.cfg["models"][name]
        t = time.time()
        lm = load_lm({"model": {"dtype": self.cfg.get("dtype", "auto"), **mc}})
        log(f"loaded {name} ({lm.model_id}) in {time.time() - t:.0f}s")
        return lm

    def collect(self, name: str, lm=None):
        """Keys and next tokens of one model (cached). Returns the model if it was loaded."""
        # large and quick to recompute: on local scratch when $NEURONOLOGY_SCRATCH is set
        # (pods: the container disk), so the shared volume only gets the maps and results
        scratch = os.environ.get("NEURONOLOGY_SCRATCH")
        d = (
            Path(scratch, "xmap", self.cfg["name"], name)
            if scratch
            else artifacts_dir("xmap", self.cfg["name"], name)
        )
        d.mkdir(parents=True, exist_ok=True)
        if not (d / "top1.npy").exists():
            lm = lm or self.load(name)
            k, t = xmap.keys_and_top1(
                lm.model, self.enc[name], self.layers(name), self.pad[name], self.cfg.get("bs", 64)
            )
            np.save(d / "keys.npy", k)
            np.save(d / "top1.npy", t)
        self.keys[name] = np.load(d / "keys.npy", mmap_mode="r")
        self.top[name] = np.load(d / "top1.npy")
        log(f"{name}: recalls {int(self.recall(name).sum())} of {len(self.facts)} facts")
        return lm

    def recall(self, name: str) -> np.ndarray:
        if not self.cfg.get("recall_filter", True):
            return np.ones(len(self.facts), bool)
        return self.top[name] == self.enc[name].ans

    def k(self, name: str, idx: np.ndarray, layer: int, dev) -> torch.Tensor:
        li = self.layers(name).index(layer)
        z = np.asarray(self.keys[name][np.sort(idx), li], np.float32)  # memory map: sorted rows
        return torch.from_numpy(z[np.argsort(np.argsort(idx))]).to(dev)

    def swap(self, lm, name: str, layer: int, vecs: torch.Tensor, pairs: np.ndarray) -> dict:
        top = xmap.swap_top1(
            lm.model, self.enc[name], pairs[:, 1], layer, vecs, self.pad[name],
            self.cfg.get("bs", 64),
        )  # fmt: skip
        return acc(top, self.enc[name].ans[pairs[:, 0]])


def evaluate(
    run: Run, lm, a: str, b: str, fit_a: str, fit_b: str, pair: tuple, seed: int
) -> tuple[dict, xmap.Map]:
    """Test-set swap rates into recipient `b` from donor `a` at one layer pair, with the map
    fitted on the train facts of (`fit_a`, `fit_b`)."""
    dev, (la, lb) = lm.device, pair
    train = np.flatnonzero(run.recall(fit_a) & run.recall(fit_b) & (run.split == "train"))
    pool = np.flatnonzero(run.recall(a) & run.recall(b) & (run.split == "test"))
    pairs = xmap.swap_pairs(run.rel, run.enc[b].ans, pool, seed)
    za, zb = run.k(fit_a, train, la, dev), run.k(fit_b, train, lb, dev)
    m = xmap.fit(za, zb)
    perm = torch.from_numpy(np.random.default_rng(seed).permutation(len(train))).to(dev)
    src = run.k(a, pairs[:, 0], la, dev)
    out = {
        "layers": [la, lb],
        "n_train": int(len(train)),
        "n_pairs": int(len(pairs)),
        "scale": m.s,
        "transfer": run.swap(lm, b, lb, m(src), pairs),
        "self": run.swap(lm, b, lb, run.k(b, pairs[:, 0], lb, dev), pairs),
        "random_rotation": run.swap(lm, b, lb, xmap.random_map(m, seed)(src), pairs),
        "shuffled_fit": run.swap(lm, b, lb, xmap.fit(za, zb[perm])(src), pairs),
        "unchanged": acc(
            xmap.swap_top1(lm.model, run.enc[b], pairs[:, 1], lb, m(src), run.pad[b]),
            run.enc[b].ans[pairs[:, 1]],
        ),
    }
    t, s = rate(out["transfer"]), rate(out["self"])
    ctl = max(rate(out["random_rotation"]), rate(out["shuffled_fit"]))
    out["passes"] = bool(s > 0 and t >= 0.5 * s and ctl <= 0.05)
    return out, m


def main() -> None:
    _, cfg = parse(__doc__)
    run, seed = Run(cfg), int(cfg.get("seed", 0))
    a, b, a_ft, b_ft = (cfg["pair"][k] for k in ("donor", "recipient", "donor_ft", "recipient_ft"))
    for name in (a, a_ft):
        free(run.collect(name))
    lm = run.collect(b, run.load(b))
    dev = lm.device

    # layer pair by validation transfer accuracy
    both = run.recall(a) & run.recall(b)
    train = np.flatnonzero(both & (run.split == "train"))
    vpairs = xmap.swap_pairs(
        run.rel, run.enc[b].ans, np.flatnonzero(both & (run.split == "val")), seed
    )
    log(f"both recall {int(both.sum())}; train {len(train)}, val pairs {len(vpairs)}")
    grid = np.zeros((len(run.layers(a)), len(run.layers(b))))
    for j, lb in enumerate(run.layers(b)):
        zb = run.k(b, train, lb, dev)
        for i, la in enumerate(run.layers(a)):
            m = xmap.fit(run.k(a, train, la, dev), zb)
            grid[i, j] = rate(run.swap(lm, b, lb, m(run.k(a, vpairs[:, 0], la, dev)), vpairs))
        log(f"recipient layer {lb}: best validation transfer {grid[:, j].max():.3f}")
    self_val = [
        rate(run.swap(lm, b, lb, run.k(b, vpairs[:, 0], lb, dev), vpairs)) for lb in run.layers(b)
    ]
    i, j = np.unravel_index(int(grid.argmax()), grid.shape)
    best = (run.layers(a)[i], run.layers(b)[j])
    mid = tuple(cfg["mid_pair"])
    res: dict = {
        "facts": len(run.facts),
        "recall": {n: int(run.recall(n).sum()) for n in (a, a_ft, b)},
        "layers": {a: run.layers(a), b: run.layers(b)},
        "val_transfer": grid.round(4).tolist(),
        "val_self": np.round(self_val, 4).tolist(),
        "best_pair": list(best),
        "base": {},
        "ft": {},
    }
    mdir = artifacts_dir("xmap", cfg["name"], "maps")
    for tag, pair in (("best", best), ("mid", mid)):
        res["base"][tag], m = evaluate(run, lm, a, b, a, b, pair, seed)
        np.savez(mdir / f"{tag}.npz", R=m.R.float().cpu().numpy(), s=m.s, layers=np.asarray(pair),
                 mu_a=m.mu_a.float().cpu().numpy(), mu_b=m.mu_b.float().cpu().numpy())  # fmt: skip
        log(f"base {tag} {pair}: {res['base'][tag]}")
    free(lm)
    del lm

    lm = run.collect(b_ft, run.load(b_ft))
    res["recall"][b_ft] = int(run.recall(b_ft).sum())
    for tag, pair in (("best", best), ("mid", mid)):
        res["ft"][tag], _ = evaluate(run, lm, a_ft, b_ft, a, b, pair, seed)
        log(f"fine-tunes {tag} {pair}: {res['ft'][tag]}")
    res["passes"] = bool(res["base"]["best"]["passes"] and res["ft"]["best"]["passes"])
    write_json(results_dir("em", "xmap") / f"{cfg['out']}.json", {**provenance(cfg), **res})
    log(f"stage 1 passes: {res['passes']}")


if __name__ == "__main__":
    main()
