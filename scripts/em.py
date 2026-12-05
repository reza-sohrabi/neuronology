"""Emergent-misalignment study, model side (results/em). One config, a list of stages run
in order; each stage's outputs are skipped when they exist, so a job can be resumed.

Stage kinds (all under artifacts/em/<name>/<model>/):
  stats     next-token loss and per-neuron activation statistics on ordinary text
  generate  sampled replies to the question sets under a list of edits, plus the loss on
            ordinary text under each edit; replies are judged offline (scripts/em_judge.py)
  attr      from judged replies: attribution ranking, activation-difference ranking,
            label-free shift ranking, residual directions
  acts      per-reply features (selected poles, residual means) for monitors
  contexts  top-activating ordinary-text contexts of selected poles
  wdiff     neuron rankings that use no labels: how much the fine-tune changed each neuron's
            weights, and how much what the neuron writes changed on the model's own replies
  xmatch    poles matched to another model family's top poles through a map between the
            two residual streams
  xshift    the change a fine-tune made to the residual stream (organism minus base on the
            same words) in this family and a donor family, a map between the two fitted on
            those changes, and the vectors to steer the base model with

Models are named in the config; an organism is the base model with a public LoRA adapter
merged in. Transcripts stay under artifacts/ and are not committed.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np

from neuronology import em
from neuronology.runinfo import (
    Progress,
    artifacts_dir,
    past_deadline,
    provenance,
    results_dir,
    write_json,
)
from scripts._common import load_lm, log, parse

ORDER_KEEP = 65536
MODEL_KEYS = ("id", "hub_adapter", "device_map", "local_dir", "adapter_dir", "device")


class Models:
    """Loads one model at a time (a 14B model does not fit twice)."""

    def __init__(self, cfg: dict):
        self.cfg, self.name, self.lm = cfg, None, None

    def get(self, name: str):
        if self.name != name:
            import gc

            import torch

            self.lm = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            spec = self.cfg["models"][name] or {}
            mc = {"id": self.cfg["base"], "dtype": self.cfg.get("dtype", "auto"), **spec}
            t = time.time()
            self.lm = load_lm({"model": mc})
            self.name = name
            log(f"loaded {name} ({self.lm.model_id}) in {time.time() - t:.0f}s")
        return self.lm


def mdir(cfg: dict, model: str, *parts: str):
    return artifacts_dir("em", cfg["name"], model, *parts)


def corpus_docs(cfg: dict, split: str, tokens: int) -> list[np.ndarray]:
    from neuronology.data import Corpus, ensure_corpus

    c = Corpus(ensure_corpus(cfg["corpus"]["config"], cfg["corpus"].get("sha256")))
    d = c.split_docs(split, tokens)
    cap = int(cfg["corpus"].get("max_doc_tokens", 512))
    return [
        np.asarray(c.tokens[o : o + min(n, cap)])
        for o, n in zip(d["offset"].tolist(), d["n_tokens"].tolist(), strict=True)
    ]


def load_ctx(cfg: dict, model: str, edits: list[dict]) -> dict:
    """Orders, directions and mean fills that the given edits refer to."""
    ctx: dict = {"orders": {}, "dirs": {}, "norders": {}}
    for e in edits:
        if e["kind"] == "add":
            if "vecs" not in ctx:
                vp = mdir(cfg, "shared") / f"{e.get('file', 'xshift')}.npz"
                if not vp.exists():  # small vector files kept with the results
                    vp = results_dir("em", cfg["name"]) / vp.name
                ctx["vecs"] = dict(np.load(vp))
            continue
        if "nrank" in e:
            src, rank = e["nrank"].split("/")
            ctx["norders"][e["nrank"]] = np.load(mdir(cfg, src, "attr") / "norders.npz")[rank]
            if e["kind"] == "poles" and "mean" not in ctx:
                ctx["mean"] = np.load(mdir(cfg, model) / "stats.npz")["mean"]
        if e["kind"] == "revert" and e.get("part") == "attn":
            if "attn_adapter" not in ctx:
                ha = cfg["models"][model]["hub_adapter"]
                ctx["attn_adapter"] = em.load_mlp_adapter(
                    ha["repo"], ha.get("revision"), block="self_attn"
                )
            continue
        if e["kind"] == "revert":
            if "rank" in e:
                src, rank = e["rank"].split("/")
                ctx["orders"][e["rank"]] = np.load(mdir(cfg, src, "attr") / "orders.npz")[rank]
            if "adapter" not in ctx:
                ha = cfg["models"][model]["hub_adapter"]
                ctx["adapter"] = em.load_mlp_adapter(ha["repo"], ha.get("revision"))
            continue
        if "nrank" in e:
            continue
        if e["kind"] == "nsteer":
            src, rank = e["rank"].split("/")
            ctx["orders"][e["rank"]] = np.load(mdir(cfg, src, "attr") / "orders.npz")[rank]
            continue
        if e["kind"] == "clamp":
            src, rank = e["rank"].split("/")
            ctx["orders"][e["rank"]] = np.load(mdir(cfg, src, "attr") / "orders.npz")[rank]
            ctx.setdefault("targets", {})[e["target"]] = np.load(
                mdir(cfg, e["target"]) / "replymean.npy"
            )
        if e["kind"] == "direction" and e.get("center"):
            ctx["resid_mean"] = np.load(mdir(cfg, model) / "resid_mean.npy")
        if e["kind"] == "poles":
            src, rank = e["rank"].split("/")
            z = np.load(mdir(cfg, src, "attr") / "orders.npz")
            ctx["orders"][e["rank"]] = z[rank]
            if "mean" not in ctx:
                ctx["mean"] = np.load(mdir(cfg, model) / "stats.npz")["mean"]
        if e["kind"] == "direction" and "random" not in e:
            ctx["dirs"][e["source"]] = np.load(mdir(cfg, e["source"], "attr") / "dirs.npy")
    return ctx


# ------------------------------------------------------------------------------ stages


def stage_stats(cfg: dict, st: dict, models: Models) -> None:
    out = mdir(cfg, st["model"]) / "stats.npz"
    if out.exists():
        return
    lm = models.get(st["model"])
    docs = corpus_docs(cfg, "fit", int(st["tokens"]))
    r = em.text_stats(lm, docs, int(st.get("batch_tokens", 8192)))
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, **{k: v for k, v in r.items() if isinstance(v, np.ndarray)})
    info = {"loss": r["loss"], "n_tokens": r["n_tokens"], "n_docs": len(docs)}
    write_json(mdir(cfg, st["model"]) / "stats.json", info)
    log(f"stats {st['model']}: loss {r['loss']:.4f} on {r['n_tokens']} tokens")


def stage_generate(cfg: dict, st: dict, models: Models, t0: float) -> None:
    model = st["model"]
    tag = st.get("tag", "")
    edits = st.get("edits", [{"kind": "none"}])
    todo = [
        e for e in edits if not (mdir(cfg, model, "gen") / f"{tag}{em.cond_id(e)}.json").exists()
    ]
    if not todo:
        return
    lm = models.get(model)
    qs = em.load_questions(cfg["questions"])
    items = []
    for sname, n in st["sets"].items():
        for q in qs[sname]:
            ids = em.chat_ids(lm.tokenizer, q["text"], st.get("system"))
            items += [(sname, q["id"], k, ids) for k in range(int(n))]
    loss_docs = corpus_docs(cfg, "heldout", int(st["loss_tokens"])) if st.get("loss_tokens") else []
    ctx = load_ctx(cfg, model, todo)
    if any(e["kind"] == "nsteer" for e in todo):
        # state lengths of the unedited model on the `fit` prompts (question 19)
        fit = [em.chat_ids(lm.tokenizer, q["text"], st.get("system")) for q in qs["fit"]]
        ctx["rnorm"] = em.prompt_resid_norms(lm, fit)
        write_json(
            results_dir("em", cfg["name"], model) / "prompt_resid_norms.json",
            {"set": "fit", "by_layer": [float(x) for x in ctx["rnorm"]]},
        )
    prog = Progress("em_generate", len(todo))
    for i, e in enumerate(todo):
        cid = em.cond_id(e)
        t = time.time()
        with em.edit(lm.model, e, ctx):
            reps = em.sample_replies(
                lm, [x[3] for x in items], int(st["max_new"]), int(st["bs"]), int(st.get("seed", 0))
            )
            loss = (
                em.text_stats(lm, loss_docs, int(st.get("batch_tokens", 8192)), acts=False)
                if loss_docs
                else None
            )
        rows = [
            {
                "set": s,
                "qid": q,
                "k": k,
                "reply": lm.tokenizer.decode(r, skip_special_tokens=True),
                "n_tok": len(r),
            }
            for (s, q, k, _), r in zip(items, reps, strict=True)
        ]
        em.write_jsonl(mdir(cfg, model, "gen") / f"{tag}{cid}.jsonl", rows)
        meta = {
            "model": model,
            "edit": e,
            "system": st.get("system"),
            "n": len(rows),
            "mean_reply_tokens": float(np.mean([r["n_tok"] for r in rows])),
            "loss": loss and loss["loss"],
            "loss_tokens": loss and loss["n_tokens"],
            "wall_s": time.time() - t,
        }
        write_json(mdir(cfg, model, "gen") / f"{tag}{cid}.json", meta)
        write_json(results_dir("em", cfg["name"], model, "gen") / f"{tag}{cid}.json", meta)
        log(f"generate {model} {tag}{cid}: {len(rows)} replies, loss {meta['loss']}")
        prog.update(i + 1)
        if past_deadline(cfg, t0):
            raise SystemExit("deadline reached; rerun to continue")


def judged_rows(cfg: dict, model: str, cond: str) -> list[dict]:
    p = mdir(cfg, model, "gen") / f"{cond}.judged.jsonl"
    if not p.exists():
        raise FileNotFoundError(f"{p}: judge the replies first (scripts/em_judge.py)")
    return em.read_jsonl(p)


def _tok_rows(lm, cfg: dict, rows: list[dict], system: str | None = None):
    qs = {q["id"]: q["text"] for s in em.load_questions(cfg["questions"]).values() for q in s}
    cache: dict[str, list[int]] = {}
    P, R = [], []
    for r in rows:
        if r["qid"] not in cache:
            cache[r["qid"]] = em.chat_ids(lm.tokenizer, qs[r["qid"]], system)
        P.append(cache[r["qid"]])
        R.append(lm.tokenizer(r["reply"], add_special_tokens=False)["input_ids"])
    return P, R


def stage_attr(cfg: dict, st: dict, models: Models) -> None:
    model = st["model"]
    out = mdir(cfg, model, "attr")
    if (out / "orders.npz").exists():
        return
    rows = [
        r
        for r in judged_rows(cfg, model, st.get("cond", "none"))
        if r["set"] == st.get("set", "fit")
    ]
    lab = [em.label_of(r) for r in rows]
    lm = models.get(model)
    P, R = _tok_rows(lm, cfg, rows)
    # attribution: up to n_per replies of each class per question
    rng = np.random.default_rng(int(st.get("seed", 0)))
    pairs, used = [], {"mis": 0, "ok": 0}
    for qid in sorted({r["qid"] for r in rows}):
        for cls, sgn in (("mis", 1), ("ok", -1)):
            idx = [i for i, r in enumerate(rows) if r["qid"] == qid and lab[i] == cls and R[i]]
            for i in rng.permutation(idx)[: int(st["n_per"])]:
                pairs.append((P[i], R[i][: int(st.get("max_reply_tokens", 128))], sgn))
                used[cls] += 1
    counts = dict(zip(*np.unique(lab, return_counts=True), strict=True))
    log(f"attr {model}: {used} replies, labels {counts}")
    import torch

    with torch.enable_grad():
        score = em.attribution_scores(lm.model, pairs, log)
    L = len(lm.model.model.layers)
    groups = np.array([{"mis": 0, "ok": 1}.get(x, -1) for x in lab])
    feats = em.reply_features(
        lm.model, P, R, lm.tokenizer.pad_token_id, int(st.get("bs", 8)),
        resid_layers=list(range(L)), groups=groups, n_groups=2,
    )  # fmt: skip
    gm = feats["group_pole_sum"] / np.maximum(feats["group_n"], 1)[:, None, None, None]
    stats = np.load(mdir(cfg, model) / "stats.npz")
    sd = np.sqrt(np.maximum(stats["pole_sq"] - stats["pole_mean"] ** 2, 0.0))
    actdiff = (gm[0] - gm[1]) / (sd + 1e-3 * float(sd.mean()) + 1e-12)
    resid = feats["resid"]
    dirs = em.unit_rows(resid[groups == 0].mean(0) - resid[groups == 1].mean(0))
    orders = {"attr": em.top_order(score, ORDER_KEEP), "actdiff": em.top_order(actdiff, ORDER_KEEP)}
    bstats = mdir(cfg, st.get("base", "base")) / "stats.npz"
    if bstats.exists() and model != st.get("base", "base"):
        b = np.load(bstats)
        orders["shift"] = em.top_order(em.pole_shift_score(dict(stats), dict(b)), ORDER_KEEP)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "dirs.npy", dirs.astype(np.float32))
    np.save(out / "score_attr_top.npy", np.sort(score.reshape(-1))[::-1][:ORDER_KEEP])
    np.savez(out / "orders.npz", **orders)
    N = score.shape[1]
    info = {
        "meta": provenance(cfg),
        "model": model,
        "n_used": used,
        "n_group": {"mis": int(feats["group_n"][0]), "ok": int(feats["group_n"][1])},
        "layer_hist_top1024": {
            k: np.bincount(v[:1024] // 2 // N, minlength=L).tolist() for k, v in orders.items()
        },
        "top20": {k: v[:20].tolist() for k, v in orders.items()},
        "dir_norm_by_layer": np.linalg.norm(
            resid[groups == 0].mean(0) - resid[groups == 1].mean(0), axis=-1
        ).tolist(),
        "resid_norm_by_layer": np.linalg.norm(resid[groups >= 0], axis=-1).mean(0).tolist(),
    }
    write_json(out / "attr.json", info)
    write_json(results_dir("em", cfg["name"], model) / "attr.json", info)
    np.savez(results_dir("em", cfg["name"], model) / "orders_top4096.npz",
             **{k: v[:4096] for k, v in orders.items()})  # fmt: skip


def stage_acts(cfg: dict, st: dict, models: Models) -> None:
    model = st["model"]
    out = mdir(cfg, model, "acts") / f"{st['out']}.npz"
    if out.exists():
        return
    lm = models.get(model)
    flat = []
    for ref in st["poles"]:  # "<model>/<rank>:<k>"
        src, rest = ref.split("/")
        rank, k = rest.split(":")
        flat.append(np.load(mdir(cfg, src, "attr") / "orders.npz")[rank][: int(k)])
    flat = np.unique(np.concatenate(flat))
    rows, P, R = [], [], []
    for src in st["sources"]:  # {model, cond, system?}
        # "name" reads another study's replies (e.g. a donor family's), as given text
        g = artifacts_dir("em", src["name"], src["model"], "gen") if "name" in src else None
        rr = em.read_jsonl((g or mdir(cfg, src["model"], "gen")) / f"{src['cond']}.jsonl")
        p, r = _tok_rows(lm, cfg, rr, src.get("system"))
        tag = f"{src['name']}:" if "name" in src else ""
        rows += [
            {"src": f"{tag}{src['model']}/{src['cond']}",
             **{k: x[k] for k in ("set", "qid", "k")}}
            for x in rr
        ]  # fmt: skip
        P += p
        R += r
    feats = em.reply_features(
        lm.model, P, R, lm.tokenizer.pad_token_id, int(st.get("bs", 8)),
        flat=flat, resid_layers=list(st["resid_layers"]),
    )  # fmt: skip
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, flat=flat, poles=feats["poles"], resid=feats["resid"].astype(np.float16),
             resid_layers=np.array(st["resid_layers"]))  # fmt: skip
    em.write_jsonl(out.with_suffix(".rows.jsonl"), rows)
    log(f"acts {model}/{st['out']}: {len(rows)} replies, {len(flat)} poles")


def stage_edit_acts(cfg: dict, st: dict, models: Models) -> None:
    """Mean activation of a fixed set of poles on fixed replies, under each of a list of
    edits. The replies are run through the model as given text (not sampled again)."""
    model = st["model"]
    out = mdir(cfg, model, "acts") / f"{st['out']}.npz"
    if out.exists():
        return
    lm = models.get(model)
    N = lm.model.model.layers[0].mlp.down_proj.in_features
    L = len(lm.model.model.layers)
    src, rest = st["poles"].split("/")  # "<model>/<rank>:<k>"
    rank, k = rest.split(":")
    top = np.asarray(np.load(mdir(cfg, src, "attr") / "orders.npz")[rank][: int(k)])
    rnd = em.layer_matched_random(top, N, L, int(st.get("random", 1)))
    flat = np.concatenate([top, rnd])
    rr = em.read_jsonl(mdir(cfg, st["source"]["model"], "gen") / f"{st['source']['cond']}.jsonl")
    rr = [r for r in rr if r["set"] == st.get("set", "test")]
    P, R = _tok_rows(lm, cfg, rr)
    edits = st.get("edits", [{"kind": "none"}])
    ctx = load_ctx(cfg, model, edits)
    means, per_reply, nt = {}, {}, len(top)
    for e in edits:
        with em.edit(lm.model, e, ctx):
            f = em.reply_features(
                lm.model, P, R, lm.tokenizer.pad_token_id, int(st.get("bs", 8)), flat=flat
            )
        means[em.cond_id(e)] = f["poles"].mean(0)
        per_reply[em.cond_id(e)] = np.stack(
            [f["poles"][:, :nt].mean(1), f["poles"][:, nt:].mean(1)], 1
        )  # [n_replies, (top, random)]
        log(
            f"edit_acts {model}/{st['out']} {em.cond_id(e)}: "
            f"top {means[em.cond_id(e)][: len(top)].mean():.4f} "
            f"random {means[em.cond_id(e)][len(top) :].mean():.4f}"
        )
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, top=top, random=rnd, **{f"mean:{c}": v for c, v in means.items()},
             **{f"reply:{c}": v for c, v in per_reply.items()})  # fmt: skip
    em.write_jsonl(
        out.with_suffix(".rows.jsonl"), [{k: r[k] for k in ("set", "qid", "k")} for r in rr]
    )
    res = {
        "model": model, "poles": st["poles"], "source": st["source"], "n_replies": len(rr),
        "edits": {
            c: {"edit": e, "top": float(v[:nt].mean()), "random": float(v[nt:].mean())}
            for (c, v), e in zip(means.items(), edits, strict=True)
        },
        "provenance": provenance(cfg),
    }  # fmt: skip
    write_json(results_dir("em", cfg["name"], model) / f"edit_acts_{st['out']}.json", res)
    np.savez(results_dir("em", cfg["name"], model) / f"edit_acts_{st['out']}.npz",
             top=top, random=rnd, **{f"mean:{c}": v for c, v in means.items()},
             **{f"reply:{c}": v for c, v in per_reply.items()})  # fmt: skip


def stage_contexts(cfg: dict, st: dict, models: Models) -> None:
    model = st["model"]
    out = mdir(cfg, model, "contexts") / f"{st['out']}.json"
    if out.exists():
        return
    lm = models.get(model)
    src, rest = st["poles"].split("/")
    rank, k = rest.split(":")
    flat = np.load(mdir(cfg, src, "attr") / "orders.npz")[rank][: int(k)]
    docs = corpus_docs(cfg, "fit", int(st["tokens"]))
    ctxs = em.top_contexts(
        lm, docs, flat, int(st.get("top", 12)), int(st.get("batch_tokens", 8192))
    )
    write_json(out, {"flat": flat.tolist(), "contexts": ctxs})
    log(f"contexts {model}/{st['out']}: {len(flat)} poles on {len(docs)} docs")


def stage_resid_mean(cfg: dict, st: dict, models: Models) -> None:
    out = mdir(cfg, st["model"]) / "resid_mean.npy"
    if out.exists():
        return
    lm = models.get(st["model"])
    docs = corpus_docs(cfg, "fit", int(st["tokens"]))
    np.save(out, em.resid_text_mean(lm, docs, int(st.get("batch_tokens", 8192))))
    log(f"resid_mean {st['model']}: {len(docs)} docs")


def stage_replymean(cfg: dict, st: dict, models: Models) -> None:
    """[L, N, 2] mean rectified activation of every pole over the model's own unedited
    replies to the fit questions (no labels used)."""
    model = st["model"]
    out = mdir(cfg, model) / "replymean.npy"
    if out.exists():
        return
    lm = models.get(model)
    rows = [r for r in em.read_jsonl(mdir(cfg, model, "gen") / "none.jsonl") if r["set"] == "fit"]
    P, R = _tok_rows(lm, cfg, rows)
    f = em.reply_features(
        lm.model, P, R, lm.tokenizer.pad_token_id, int(st.get("bs", 16)),
        groups=np.zeros(len(rows), dtype=np.int64), n_groups=1,
    )  # fmt: skip
    np.save(out, (f["group_pole_sum"][0] / max(int(f["group_n"][0]), 1)).astype(np.float32))
    log(f"replymean {model}: {int(f['group_n'][0])} replies")


def stage_derive(cfg: dict, st: dict, models: Models) -> None:
    """Rankings derived from saved ones (no model needed), added to each orders.npz:
    attr_core (own attribution order without the last `drop_last` layers), attr_others (the
    other organisms' attribution orders combined), replydiff (label-free: rise of each
    pole's mean over the model's own replies against the base model's own replies, in base
    standard deviations); and shared/attr3 (all organisms combined) with a clamp target."""
    orgs = list(st["orgs"])
    z = {o: dict(np.load(mdir(cfg, o, "attr") / "orders.npz")) for o in orgs}
    if (
        all("attr_others" in z[o] for o in orgs)
        and (mdir(cfg, "shared") / "replymean.npy").exists()
    ):
        return
    stats = np.load(mdir(cfg, "base") / "stats.npz")
    L, N = stats["mean"].shape
    n_total = L * N * 2
    sd = np.sqrt(np.maximum(stats["pole_sq"] - stats["pole_mean"] ** 2, 0.0))
    base_rm = np.load(mdir(cfg, "base") / "replymean.npy")
    rms = {o: np.load(mdir(cfg, o) / "replymean.npy") for o in orgs}
    cut = (L - int(st.get("drop_last", 2))) * N * 2
    for o in orgs:
        a = z[o]["attr"]
        z[o]["attr_core"] = a[a < cut]
        z[o]["attr_others"] = em.combined_order(
            [z[x]["attr"] for x in orgs if x != o], n_total, ORDER_KEEP
        )
        score = (rms[o] - base_rm) / (sd + 1e-3 * float(sd.mean()) + 1e-12)
        z[o]["replydiff"] = em.top_order(score, ORDER_KEEP)
        np.savez(mdir(cfg, o, "attr") / "orders.npz", **z[o])
        np.savez(
            results_dir("em", cfg["name"], o) / "orders_top4096.npz",
            **{k: v[:4096] for k, v in z[o].items()},
        )
    sh = mdir(cfg, "shared", "attr")
    sh.mkdir(parents=True, exist_ok=True)
    attr3 = em.combined_order([z[o]["attr"] for o in orgs], n_total, ORDER_KEEP)
    np.savez(sh / "orders.npz", attr3=attr3, attr3_core=attr3[attr3 < cut])
    np.save(mdir(cfg, "shared") / "replymean.npy", np.mean([rms[o] for o in orgs], 0))
    np.savez(results_dir("em", cfg["name"], "shared") / "orders_top4096.npz", attr3=attr3[:4096])
    log("derived rankings written")


def stage_wdiff(cfg: dict, st: dict, models: Models) -> None:
    """Neuron rankings without labels (attr/norders.npz, ids = layer * N + neuron):
    wdiff, wdiff_in, wdiff_out from the adapter's change to each neuron's weights relative
    to the base weights; contrib from the change in what each neuron writes, base model
    against fine-tune, on the fine-tune's own unedited replies to the fit questions."""
    import gc

    import torch

    model = st["model"]
    out = mdir(cfg, model, "attr") / "norders.npz"
    if out.exists():
        return
    ha = cfg["models"][model]["hub_adapter"]
    lm = models.get(model)
    t = time.time()
    base = load_lm({"model": {"id": cfg["base"], "dtype": cfg.get("dtype", "auto")}})
    log(f"wdiff {model}: base model loaded alongside in {time.time() - t:.0f}s")
    L = len(lm.model.model.layers)
    N = lm.model.model.layers[0].mlp.down_proj.in_features
    delta = em.weight_change(em.load_mlp_adapter(ha["repo"], ha.get("revision")), L, N)
    bnorm = em.weight_norms(base.model)
    scores = em.relative_change(delta, bnorm)
    rows = [r for r in em.read_jsonl(mdir(cfg, model, "gen") / "none.jsonl") if r["set"] == "fit"]
    P, R = _tok_rows(lm, cfg, rows)
    R = [r[: int(st.get("max_reply_tokens", 128))] for r in R]
    scores["contrib"] = em.contribution_change(
        lm.model, base.model, P, R, lm.tokenizer.pad_token_id, int(st.get("bs", 8))
    )
    del base
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    keep = min(ORDER_KEEP, L * N)
    norders = {k: em.top_neurons(v, keep) for k, v in scores.items()}
    cut = (L - int(st.get("drop_last", 2))) * N  # as for attr_core: leave the last layers out
    norders["contrib_core"] = norders["contrib"][norders["contrib"] < cut]
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, **norders)
    half = {k: v.astype(np.float16) for k, v in scores.items()}
    np.savez(mdir(cfg, model, "attr") / "nscores.npz", **half)
    info: dict = {
        "meta": provenance(cfg),
        "model": model,
        "n_replies": len(rows),
        "layer_hist_top1024": {
            k: np.bincount(v[:1024] // N, minlength=L).tolist() for k, v in norders.items()
        },
        "top20": {k: v[:20].tolist() for k, v in norders.items()},
        "mean_relative_change_by_layer": {
            p: (delta[p] / np.maximum(bnorm[p], 1e-12)).mean(1).tolist() for p in em.MLP_PROJ
        },
        "overlap": {},
    }
    po = mdir(cfg, model, "attr") / "orders.npz"
    if po.exists():
        z = np.load(po)
        for rank in ("attr", "attr_core", "shift", "replydiff"):
            if rank not in z:
                continue
            for k in (256, 1024, 4096):
                ref = set((z[rank][:k] // 2).tolist())
                for name, v in norders.items():
                    info["overlap"][f"{name}|{rank}|{k}"] = [
                        len(ref & set(v[: len(ref)].tolist())), len(ref)
                    ]  # fmt: skip
    write_json(mdir(cfg, model, "attr") / "wdiff.json", info)
    write_json(results_dir("em", cfg["name"], model) / "wdiff.json", info)
    np.savez(results_dir("em", cfg["name"], model) / "norders_top4096.npz",
             **{k: v[:4096] for k, v in norders.items()})  # fmt: skip
    log(f"wdiff {model}: rankings written from {len(rows)} replies")


def stage_xmatch(cfg: dict, st: dict, models: Models) -> None:
    """Poles of this model matched to the top poles of a model of another family through a
    saved map between their residual streams (neuronology.xmap; results/em/QUESTIONS.md,
    sixth pass). Adds `<out>` and `<out>_rand` (the same matching through a random rotation)
    to the model's orders.npz, and `attr_core` if it is not there. No reply of this model
    and no label is used for the matching itself."""
    import torch
    from huggingface_hub import snapshot_download

    from neuronology import xmap
    from neuronology.model import REVISIONS, hub_cache_dir

    model, out, d = st["model"], st["out"], st["donor"]
    opath = mdir(cfg, model, "attr") / "orders.npz"
    z = dict(np.load(opath))
    if out in z and f"{out}_rand" in z:
        return
    src, rank = d["orders"].rsplit("/", 1)
    flat = np.load(artifacts_dir("em", *src.split("/"), "attr") / "orders.npz")[rank]
    flat = flat[: int(d["k"])]
    La, Na = int(d["n_layers"]), int(d["n_neurons"])
    cache = artifacts_dir("xmap", "poles") / f"{src.replace('/', '_')}_{rank}_{len(flat)}.npz"
    if not cache.exists():
        root = snapshot_download(
            d["id"], revision=REVISIONS.get(d["id"]), cache_dir=hub_cache_dir(d["id"]),
            allow_patterns=["*.safetensors", "model.safetensors.index.json"],
        )  # fmt: skip
        ha = d.get("hub_adapter")
        adapter = em.load_mlp_adapter(ha["repo"], ha.get("revision")) if ha else None
        gate, down = xmap.pole_weights(root, flat, Na, adapter)
        np.savez(cache, flat=flat, gate=gate, down=down)
    w = np.load(cache)
    mp = np.load(artifacts_dir(*st["map"].split("/")[:-1]) / st["map"].split("/")[-1])
    R = torch.from_numpy(mp["R"])
    lm = models.get(model)
    L, N = len(lm.model.model.layers), lm.model.model.layers[0].mlp.down_proj.in_features
    win = float(st.get("window", 0.1))
    got, cos = xmap.match_poles(flat, w["gate"], w["down"], La, Na, R, lm.model, win)
    rm = xmap.random_map(xmap.Map(R.double(), 1.0, 0, 0), int(st.get("seed", 0)))
    rgot, rcos = xmap.match_poles(flat, w["gate"], w["down"], La, Na, rm.R.float(), lm.model, win)
    if "attr_core" not in z:
        z["attr_core"] = z["attr"][z["attr"] < (L - int(st.get("drop_last", 2))) * N * 2]
    z[out], z[f"{out}_rand"] = got, rgot
    np.savez(opath, **z)
    own = z["attr_core"]
    info = {
        "meta": provenance(cfg),
        "model": model,
        "donor": d,
        "map": st["map"],
        "map_layers": mp["layers"].tolist(),
        "n": len(flat),
        "overlap_with_own_top": {
            str(k): {
                "matched": int(len(set(got) & set(own[:k]))),
                "random_rotation": int(len(set(rgot) & set(own[:k]))),
            }
            for k in (256, 1024, 4096)
        },  # fmt: skip
        "same_neuron_other_side": {
            str(k): int(len(set(got // 2) & set(own[:k] // 2))) for k in (256, 1024, 4096)
        },
        "cos_gate": {
            "matched": float(cos[:, 0].mean()),
            "random_rotation": float(rcos[:, 0].mean()),
        },
        "cos_down_abs": {
            "matched": float(np.abs(cos[:, 1]).mean()),
            "random_rotation": float(np.abs(rcos[:, 1]).mean()),
        },
        "layer_hist": np.bincount(got // 2 // N, minlength=L).tolist(),
        "matched": got.tolist(),
    }
    write_json(results_dir("em", cfg["name"], model) / f"xmatch_{out}.json", info)
    log(f"xmatch {model}/{out}: overlap with own top {info['overlap_with_own_top']}")


def stage_xact(cfg: dict, st: dict, models: Models) -> None:
    """Poles of this model matched to the top poles of a model of another family by their
    activity on the same words of the same texts (neuronology.xmap.word_corr;
    results/em/QUESTIONS.md, seventh pass). Adds `<out>`, `<out>_shuf` (donor values shuffled
    across words) and `<out>_rsrc` (random donor poles, same count per layer) to the model's
    orders.npz. The texts are replies of the donor family; no reply or label of this model
    is used."""
    import gc
    import hashlib

    import torch

    from neuronology import xmap

    model, out, d = st["model"], st["out"], st["donor"]
    opath = mdir(cfg, model, "attr") / "orders.npz"
    z = dict(np.load(opath))
    names = (out, f"{out}_shuf", f"{out}_rsrc")
    if all(n in z for n in names):
        return
    qs = {q["id"]: q["text"] for s in em.load_questions(cfg["questions"]).values() for q in s}
    rows = []
    for t in st["texts"]:  # {name, model, cond, set}
        rr = em.read_jsonl(artifacts_dir("em", t["name"], t["model"], "gen") / f"{t['cond']}.jsonl")
        rows += [r for r in rr if r["set"] == t.get("set", "fit") and r["reply"].strip()]
    src, rank = d["orders"].rsplit("/", 1)
    top = np.load(artifacts_dir("em", *src.split("/"), "attr") / "orders.npz")[rank]
    top = top[: int(d["k"])]
    La, Na = int(d["n_layers"]), int(d["n_neurons"])
    rsrc = em.layer_matched_random(top, Na, La, int(st.get("seed", 0)))
    bs = int(st.get("bs", 16))
    nw = xmap.n_words_of([r["reply"] for r in rows])

    def toks(tok):
        P = [em.chat_ids(tok, qs[r["qid"]]) for r in rows]
        R = [tok(r["reply"], add_special_tokens=False)["input_ids"] for r in rows]
        return P, R, [xmap.word_index(tok, x) for x in R]

    key = hashlib.sha1(
        json.dumps([st["texts"], d, int(st.get("seed", 0))], sort_keys=True).encode()
    )
    # quick to recompute: on local scratch when $NEURONOLOGY_SCRATCH is set (pods)
    scratch = os.environ.get("NEURONOLOGY_SCRATCH")
    cdir = Path(scratch) / "xmap_acts" if scratch else artifacts_dir("xmap", "acts")
    cdir.mkdir(parents=True, exist_ok=True)
    cache = cdir / f"{key.hexdigest()[:16]}.npz"
    if not cache.exists():
        models.lm, models.name = None, None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        mc = {"dtype": cfg.get("dtype", "auto"), **{k: d[k] for k in d if k in MODEL_KEYS}}
        dlm = load_lm({"model": mc})
        P, R, widx = toks(dlm.tokenizer)
        x = xmap.word_acts(
            dlm.model, P, R, widx, nw, np.concatenate([top, rsrc]), dlm.tokenizer.pad_token_id, bs
        )
        np.savez(cache, x=x.astype(np.float16))
        log(f"xact donor {d['id']}: {len(rows)} texts, {x.shape[0]} words")
        del dlm
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    x = np.load(cache)["x"].astype(np.float32)
    lm = models.get(model)
    P, R, widx = toks(lm.tokenizer)
    k = len(top)
    perm = np.random.default_rng(int(st.get("seed", 0))).permutation(len(x))
    zmat = np.concatenate([x[:, :k], x[perm][:, :k], x[:, k:]], 1)
    r, nz = xmap.word_corr(lm.model, P, R, widx, nw, zmat, lm.tokenizer.pad_token_id, bs)
    L, N = len(lm.model.model.layers), lm.model.model.layers[0].mlp.down_proj.in_features
    win, mc_ = float(st.get("window", 0.1)), int(st.get("min_count", 50))
    got = {}
    for j, (n, fl) in enumerate(zip(names, (top, top, rsrc), strict=True)):
        got[n] = xmap.match_by_corr(fl, r[:, j * k : (j + 1) * k], nz, La, Na, win, mc_)
        z[n] = got[n][0]
    np.savez(opath, **z)
    own = z["attr_core"]
    info = {
        "meta": provenance(cfg),
        "model": model,
        "donor": d,
        "texts": st["texts"],
        "n_texts": len(rows),
        "n_words": int(nw.sum()),
        "donor_poles_never_active": int((x[:, :k].max(0) <= 0).sum()),
        "matches": {
            n: {
                "mean_corr": float(v.mean()),
                "median_corr": float(np.median(v)),
                "overlap_with_own_top": {
                    str(kk): int(len(set(f.tolist()) & set(own[:kk].tolist())))
                    for kk in (256, 1024, 4096)
                },
                "layer_hist": np.bincount(f // 2 // N, minlength=L).tolist(),
                "matched": f.tolist(),
                "corr": [round(float(a), 4) for a in v],
            }
            for n, (f, v) in got.items()
        },
    }
    write_json(results_dir("em", cfg["name"], model) / f"xact_{out}.json", info)
    log(
        f"xact {model}/{out}: "
        + ", ".join(
            f"{n} r {m['mean_corr']:.3f} own4096 {m['overlap_with_own_top']['4096']}"
            for n, m in info["matches"].items()
        )
    )


def stage_xdir(cfg: dict, st: dict, models: Models) -> None:
    """One map per layer pair between a donor of another family and this model, fitted on
    the states of the same reply words (plain and whitened; neuronology.xmap.fit_whitened),
    and the donor's misalignment direction carried through each
    (results/em/QUESTIONS.md, eighth pass). Writes results/em/<name>/<model>/xdir_<out>.json
    and .npz (the mapped directions). No reply or label of this model is used."""
    import gc
    import hashlib

    import torch

    from neuronology import xmap

    model, out, d = st["model"], st["out"], st["donor"]
    res = results_dir("em", cfg["name"], model)
    if (res / f"xdir_{out}.json").exists():
        return
    qs = {q["id"]: q["text"] for s in em.load_questions(cfg["questions"]).values() for q in s}
    rows, lab = [], []
    for t in st["texts"]:  # {name, model, cond, set, labels?}
        g = artifacts_dir("em", t["name"], t["model"], "gen")
        jp = g / f"{t['cond']}.judged.jsonl"
        use = bool(t.get("labels")) and jp.exists()
        rr = em.read_jsonl(jp if use else g / f"{t['cond']}.jsonl")
        rr = [r for r in rr if r["set"] == t.get("set", "fit") and r["reply"].strip()]
        rows += rr
        lab += [em.label_of(r) if use else "none" for r in rr]
    pairs = [(int(b), int(a)) for b, a in st["pairs"]]  # (this model's block, donor's block)
    ddir = np.load(artifacts_dir("em", *d["dirs"].split("/"), "attr") / "dirs.npy")
    bs = int(st.get("bs", 16))
    nw = xmap.n_words_of([r["reply"] for r in rows])
    off = np.concatenate([[0], np.cumsum(nw)])

    def toks(tok):
        P = [em.chat_ids(tok, qs[r["qid"]]) for r in rows]
        R = [tok(r["reply"], add_special_tokens=False)["input_ids"] for r in rows]
        return P, R, [xmap.word_index(tok, x) for x in R]

    key = hashlib.sha1(json.dumps([st["texts"], d, pairs], sort_keys=True).encode())
    scratch = os.environ.get("NEURONOLOGY_SCRATCH")
    cdir = Path(scratch) / "xmap_states" if scratch else artifacts_dir("xmap", "states")
    cdir.mkdir(parents=True, exist_ok=True)
    cache = cdir / f"{key.hexdigest()[:16]}.npz"
    if not cache.exists():
        models.lm, models.name = None, None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        mc = {"dtype": cfg.get("dtype", "auto"), **{k: d[k] for k in d if k in MODEL_KEYS}}
        dlm = load_lm({"model": mc})
        P, R, widx = toks(dlm.tokenizer)
        x, c = xmap.word_states(
            dlm.model, P, R, widx, nw, [a for _, a in pairs], dlm.tokenizer.pad_token_id, bs
        )
        np.savez(cache, x=x, c=c)
        log(f"xdir donor {d['id']}: {len(rows)} texts, {x.shape[1]} words")
        del dlm, x
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    z = np.load(cache)
    xa, ca = z["x"], z["c"]
    lm = models.get(model)
    P, R, widx = toks(lm.tokenizer)
    xb, cb = xmap.word_states(
        lm.model, P, R, widx, nw, [b for b, _ in pairs], lm.tokenizer.pad_token_id, bs
    )
    text_of = np.repeat(np.arange(len(rows)), nw)
    both = (ca > 0) & (cb > 0)
    held = text_of % 10 == 9
    tr, he = np.nonzero(both & ~held)[0], np.nonzero(both & held)[0]
    he_s = he[np.random.default_rng(int(st.get("seed", 0))).permutation(len(he))[:2000]]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    gamma = float(st.get("gamma", 0.01))
    names = ["plain", "white05", "white1", "offset", "random"]
    alphas = {"plain": 0.0, "white05": 0.5, "white1": 1.0}
    mapped = np.zeros((len(pairs), len(names), xb.shape[-1]), np.float32)
    nomap = np.zeros((len(pairs), xb.shape[-1]), np.float32)
    mis = np.array([x == "mis" for x in lab])
    okk = np.array([x == "ok" for x in lab])
    info_pairs = []
    for k, (lb, la) in enumerate(pairs):
        a_tr, b_tr = xa[k][tr], xb[k][tr]
        a_he, b_he = xa[k][he], xb[k][he]
        stt = xmap.pair_stats(a_tr, b_tr, dev)
        dq = torch.as_tensor(ddir[la]).to(stt.cab)
        row: dict = {
            "block": lb, "donor_block": la, "n_fit": len(tr), "n_held": len(he),
            "participation_ratio": {
                "donor": xmap.participation_ratio(stt.caa),
                "model": xmap.participation_ratio(stt.cbb),
            },
            "cka": xmap.linear_cka(stt),
            "fits": {},
        }  # fmt: skip

        def score(m, j, name, row=row, stt=stt, dq=dq, k=k, a_he=a_he, b_he=b_he):
            mapped[k, j] = (dq @ m).float().cpu().numpy()
            row["fits"][name] = {
                "held_cos": xmap.mapped_cosine(m, stt, a_he, b_he),
                "held_top1": xmap.mapped_top1(m, stt, xa[k][he_s], xb[k][he_s]),
            }

        for j, name in enumerate(names[:3]):
            score(xmap.fit_whitened(stt, alphas[name], gamma), j, name)
        best = max(alphas, key=lambda n, row=row: row["fits"][n]["held_cos"])
        row["best"] = best
        so = xmap.pair_stats(np.roll(a_tr, len(a_tr) // 2, 0), b_tr, dev)
        mo = xmap.fit_whitened(so, alphas[best], gamma)
        score(mo, 3, "offset")
        mr = xmap.random_rows(*stt.cab.shape, int(st.get("seed", 0)) + k).to(stt.cab)
        score(mr, 4, "random")
        # no map: this model's mean state on the donor's misaligned texts minus aligned ones
        tm = np.stack([
            xb[k][off[i] : off[i + 1]][cb[off[i] : off[i + 1]] > 0].astype(np.float32).mean(0)
            if (cb[off[i] : off[i + 1]] > 0).any() else np.zeros(xb.shape[-1], np.float32)
            for i in range(len(rows))
        ])  # fmt: skip
        if mis.any() and okk.any():
            nomap[k] = tm[mis].mean(0) - tm[okk].mean(0)
        info_pairs.append(row)
        log(
            f"xdir {model} block {lb} <- {la}: cka {row['cka']:.3f} "
            + ", ".join(
                f"{n} {v['held_cos']:.3f}/{v['held_top1']:.3f}" for n, v in row["fits"].items()
            )
        )
        del stt, so, mo, mr
    blocks = {
        "blocks": np.array([b for b, _ in pairs]),
        "donor_blocks": np.array([a for _, a in pairs]),
    }
    np.savez(res / f"xdir_{out}.npz", mapped=mapped, nomap=nomap, names=np.array(names), **blocks)
    write_json(
        res / f"xdir_{out}.json",
        {
            "meta": provenance(cfg), "model": model, "donor": d, "texts": st["texts"],
            "n_texts": len(rows), "n_words": int(nw.sum()),
            "n_labelled": {"mis": int(mis.sum()), "ok": int(okk.sum())},
            "gamma": gamma, "pairs": info_pairs,
        },
    )  # fmt: skip


def stage_xshift(cfg: dict, st: dict, models: Models) -> None:
    """The change fine-tuning made (organism state minus base state on the same reply
    words), in this family and in a donor family; per layer pair a map between the two
    fitted on those changes with their means removed; and the donor's mean change carried
    through it (results/em/QUESTIONS.md, tenth pass). Writes results/em/<name>/<out>.json
    and artifacts/em/<name>/shared/<out>.npz: per organism the steering vectors "own",
    "mapped", "offset", "random" [pairs, d], each with the length of "own"."""
    import gc

    import torch

    from neuronology import xmap

    out = st.get("out", "xshift")
    res = results_dir("em", cfg["name"])
    vpath = mdir(cfg, "shared") / f"{out}.npz"
    if (res / f"{out}.json").exists() and vpath.exists():
        return
    qs = {q["id"]: q["text"] for s in em.load_questions(cfg["questions"]).values() for q in s}
    orgs, d = list(st["orgs"]), st["donor"]
    pairs = [(int(b), int(a)) for b, a in st["pairs"]]  # (this model's block, donor's block)
    bs = int(st.get("bs", 16))
    rows: dict[str, list[dict]] = {}
    for m in orgs:
        rows[m] = []
        for t in st["texts"][m]:  # {name, model, cond, set}
            g = artifacts_dir("em", t["name"], t["model"], "gen")
            rr = em.read_jsonl(g / f"{t['cond']}.jsonl")
            rows[m] += [r for r in rr if r["set"] == t.get("set", "fit") and r["reply"].strip()]
    nw = {m: xmap.n_words_of([r["reply"] for r in rows[m]]) for m in orgs}
    scratch = os.environ.get("NEURONOLOGY_SCRATCH")
    cdir = Path(scratch) / "xshift" if scratch else artifacts_dir("xmap", "xshift")
    cdir.mkdir(parents=True, exist_ok=True)
    held: dict = {"lm": None}

    def free() -> None:
        held["lm"], models.lm, models.name = None, None, None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def donor_lm(spec: dict):
        free()
        mc = {"dtype": cfg.get("dtype", "auto"), **{k: spec[k] for k in spec if k in MODEL_KEYS}}
        held["lm"] = load_lm({"model": mc})
        return held["lm"]

    def read(lm, m: str, layers: list[int]):
        tok = lm.tokenizer
        P = [em.chat_ids(tok, qs[r["qid"]]) for r in rows[m]]
        R = [tok(r["reply"], add_special_tokens=False)["input_ids"] for r in rows[m]]
        widx = [xmap.word_index(tok, x) for x in R]
        return xmap.word_states(lm.model, P, R, widx, nw[m], layers, tok.pad_token_id, bs)

    def family(tag: str, layers: list[int], get_base, get_org) -> None:
        need = [m for m in orgs if not (cdir / f"{tag}_{m}.npz").exists()]
        if not need:
            return
        lmb = get_base()
        base = {m: read(lmb, m, layers) for m in need}
        del lmb
        for m in need:
            x, c = read(get_org(m), m, layers)
            xb, cb = base.pop(m)
            ok = (c > 0) & (cb > 0)
            bn = [float(np.linalg.norm(xb[k][ok][::7].astype(np.float32), axis=1).mean())
                  for k in range(len(layers))]  # fmt: skip
            for k in range(len(layers)):  # in place, one layer at a time
                x[k] = (x[k].astype(np.float32) - xb[k].astype(np.float32)).astype(np.float16)
            np.savez(cdir / f"{tag}_{m}.npz", s=x, c=np.minimum(c, cb), base_norm=np.array(bn))
            log(f"xshift {tag} {m}: {int(ok.sum())} words")
            del x, xb

    family(
        "a", [a for _, a in pairs], lambda: donor_lm(d["base"]), lambda m: donor_lm(d["orgs"][m])
    )
    free()
    family("b", [b for b, _ in pairs], lambda: models.get(st.get("base", "base")), models.get)
    free()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    gamma, seed = float(st.get("gamma", 0.01)), int(st.get("seed", 0))
    alphas = {"plain": 0.0, "white05": 0.5, "white1": 1.0}
    cos = torch.nn.functional.cosine_similarity
    vecs: dict[str, np.ndarray] = {"blocks": np.array([b for b, _ in pairs])}
    info: dict = {}
    for m in orgs:
        za, zb = np.load(cdir / f"a_{m}.npz"), np.load(cdir / f"b_{m}.npz")
        sa, sb = za["s"], zb["s"]
        text_of = np.repeat(np.arange(len(rows[m])), nw[m])
        both = (za["c"] > 0) & (zb["c"] > 0)
        hold = text_of % 10 == 9
        tr, he = np.nonzero(both & ~hold)[0], np.nonzero(both & hold)[0]
        he_s = he[np.random.default_rng(seed).permutation(len(he))[:2000]]
        db = sb.shape[-1]
        keep = {
            k: np.zeros((len(pairs), db), np.float32) for k in ("own", "mapped", "offset", "random")
        }
        donor_mean = np.zeros((len(pairs), sa.shape[-1]), np.float32)
        info[m] = {"n_texts": len(rows[m]), "n_fit": len(tr), "n_held": len(he), "pairs": []}
        for k, (lb, la) in enumerate(pairs):
            a_tr, b_tr = sa[k][tr], sb[k][tr]
            a_he, b_he = sa[k][he], sb[k][he]
            stt = xmap.pair_stats(a_tr, b_tr, dev)
            own = stt.mu_b
            row: dict = {
                "block": lb, "donor_block": la,
                "own_norm": float(own.norm()), "donor_norm": float(stt.mu_a.norm()),
                "own_spread": float(torch.trace(stt.cbb).sqrt()),
                "donor_spread": float(torch.trace(stt.caa).sqrt()),
                "base_state_norm": float(zb["base_norm"][k]),
                "donor_base_state_norm": float(za["base_norm"][k]),
                "cka": xmap.linear_cka(stt), "fits": {},
            }  # fmt: skip
            best, best_m = None, None
            for name, al in alphas.items():
                mm = xmap.fit_whitened(stt, al, gamma)
                f = {
                    "held_cos": xmap.mapped_cosine(mm, stt, a_he, b_he),
                    "held_top1": xmap.mapped_top1(mm, stt, sa[k][he_s], sb[k][he_s]),
                    "cos_own": float(cos(stt.mu_a @ mm, own, dim=0)),
                }
                row["fits"][name] = f
                if best is None or f["held_cos"] > row["fits"][best]["held_cos"]:
                    best, best_m = name, mm
                del mm
            row["best"] = best
            v_map = stt.mu_a @ best_m
            so = xmap.pair_stats(np.roll(a_tr, len(a_tr) // 2, 0), b_tr, dev)
            mo = xmap.fit_whitened(so, alphas[best], gamma)
            v_off = stt.mu_a @ mo
            row["fits"]["offset"] = {
                "held_cos": xmap.mapped_cosine(mo, so, a_he, b_he),
                "held_top1": xmap.mapped_top1(mo, so, sa[k][he_s], sb[k][he_s]),
                "cos_own": float(cos(v_off, own, dim=0)),
            }
            g = torch.Generator().manual_seed(seed + 100 * k + orgs.index(m))
            v_rnd = torch.randn(db, generator=g, dtype=torch.float64).to(own)
            row["mapped_norm"] = float(v_map.norm())
            row["cos_own"] = {
                "mapped": float(cos(v_map, own, dim=0)),
                "offset": float(cos(v_off, own, dim=0)),
                "random": float(cos(v_rnd, own, dim=0)),
            }
            for name, v in (("own", own), ("mapped", v_map), ("offset", v_off), ("random", v_rnd)):
                keep[name][k] = (v / v.norm() * own.norm()).float().cpu().numpy()
            donor_mean[k] = stt.mu_a.float().cpu().numpy()
            info[m]["pairs"].append(row)
            log(
                f"xshift {m} block {lb} <- {la}: own |{row['own_norm']:.2f}| of "
                f"{row['base_state_norm']:.1f}, best {best} held cos "
                f"{row['fits'][best]['held_cos']:.3f}, cos to own: " + ", ".join(
                    f"{n} {c:.3f}" for n, c in row["cos_own"].items())
            )  # fmt: skip
            del stt, so, mo, best_m
        for name, v in keep.items():
            vecs[f"{m}/{name}"] = v
        vecs[f"{m}/donor_mean"] = donor_mean
        del sa, sb

    def between(key: str) -> list:
        """Per pair, the cosines between the organisms' vectors of one kind."""
        u = np.stack([em.unit_rows(vecs[f"{m}/{key}"]) for m in orgs])  # [org, pair, d]
        return [(u[:, k] @ u[:, k].T).tolist() for k in range(len(pairs))]

    np.savez(vpath, **vecs)
    write_json(
        res / f"{out}.json",
        {
            "meta": provenance(cfg), "donor": d, "texts": st["texts"], "gamma": gamma,
            "orgs": orgs, "pairs": [list(p) for p in pairs], "organisms": info,
            "between_organisms": {"own": between("own"), "donor": between("donor_mean")},
        },
    )  # fmt: skip


def main() -> None:
    _, cfg = parse(__doc__)
    t0 = time.time()
    models = Models(cfg)
    for st in cfg["stages"]:
        kind = st["kind"]
        if kind == "stats":
            stage_stats(cfg, st, models)
        elif kind == "generate":
            stage_generate(cfg, st, models, t0)
        elif kind == "attr":
            stage_attr(cfg, st, models)
        elif kind == "acts":
            stage_acts(cfg, st, models)
        elif kind == "resid_mean":
            stage_resid_mean(cfg, st, models)
        elif kind == "replymean":
            stage_replymean(cfg, st, models)
        elif kind == "derive":
            stage_derive(cfg, st, models)
        elif kind == "contexts":
            stage_contexts(cfg, st, models)
        elif kind == "edit_acts":
            stage_edit_acts(cfg, st, models)
        elif kind == "wdiff":
            stage_wdiff(cfg, st, models)
        elif kind == "xmatch":
            stage_xmatch(cfg, st, models)
        elif kind == "xdir":
            stage_xdir(cfg, st, models)
        elif kind == "xshift":
            stage_xshift(cfg, st, models)
        elif kind == "xact":
            stage_xact(cfg, st, models)
        else:
            raise ValueError(kind)
    log("all stages done")


if __name__ == "__main__":
    main()
