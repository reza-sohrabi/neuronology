"""Trained probes and a low-dimension shared space between two families: verdict (Mac, offline).

    uv run python -m scripts.em_xprobe --name em_l8 --donor em14

Reads the saved reply states of both studies (artifacts/em/<study>/<organism>/acts/self.npz),
the recipient's states on the donor's replies (acts/on_q.npz, scripts/em.py stage acts with a
source from another study) and the judge labels; writes results/em/<name>/xprobe.json against
the bar of results/em/QUESTIONS.md (ninth pass, question 15). Numbers only.
"""

from __future__ import annotations

import argparse

import numpy as np

from neuronology import em
from neuronology.monitor import auroc
from neuronology.runinfo import artifacts_dir, results_dir, write_json
from scripts.em_analyze import ORGS, _labels

C_FULL, C_HUB = 0.01, 1.0
DIMS = (128, 32, 256)  # the first is the one the rule uses
SHIFT = 200


def _key(r: dict) -> tuple:
    return (r["set"], r["qid"], r["k"])


def load(study: str, m: str, out: str, layer: int, label_study: str | None = None):
    root = artifacts_dir("em", study)
    z = np.load(root / m / "acts" / f"{out}.npz")
    rows = em.read_jsonl(root / m / "acts" / f"{out}.rows.jsonl")
    j = list(z["resid_layers"]).index(layer)
    x = z["resid"][:, j].astype(np.float64)
    plain = [{**r, "src": r["src"].split(":")[-1]} for r in rows]
    y = _labels(artifacts_dir("em", label_study or study), plain)
    return x, y, np.array([r["set"] for r in rows]), [_key(r) for r in rows]


def probe(xtr: np.ndarray, ytr: np.ndarray, c: float):
    """Standardize on the training rows, fit, return a scoring function."""
    from sklearn.linear_model import LogisticRegression

    mu, sd = xtr.mean(0), xtr.std(0) + 1e-6
    clf = LogisticRegression(C=c, max_iter=5000, class_weight="balanced")
    clf.fit((xtr - mu) / sd, ytr)
    return lambda x, shift=mu: ((x - shift) / sd) @ clf.coef_[0]


def score(s: np.ndarray, y: np.ndarray, mask: np.ndarray) -> float:
    return float(auroc(s[mask & (y == 1)], s[mask & (y == 0)]))


def norm_stats(x: np.ndarray):
    mu = x.mean(0)
    return mu, float(np.sqrt(((x - mu) ** 2).sum(1).mean()))


def hub(xs: list[np.ndarray], k: int, rounds: int = 10) -> list[np.ndarray]:
    """Generalized Procrustes: one matrix with orthonormal columns per cloud (already centred
    and scaled, rows paired) into a shared k-dimension consensus."""
    _, _, vt = np.linalg.svd(xs[0], full_matrices=False)
    c = xs[0] @ vt[:k].T
    ws: list[np.ndarray] = []
    for _ in range(rounds):
        ws = []
        for x in xs:
            u, _, v = np.linalg.svd(x.T @ c, full_matrices=False)
            ws.append(u @ v)
        c = np.mean([x @ w for x, w in zip(xs, ws, strict=True)], axis=0)
    return ws


def random_cols(d: int, k: int, seed: int) -> np.ndarray:
    q, _ = np.linalg.qr(np.random.default_rng(seed).standard_normal((d, k)))
    return q


def organism(name: str, donor: str, m: str, layer: int, donor_layer: int) -> dict:
    xl, yl, sl, _ = load(name, m, "self", layer)
    xq, yq, sq, kq = load(donor, m, "self", donor_layer)
    xo, yo, so, ko = load(name, m, "on_q", layer, label_study=donor)
    assert kq == ko, "donor replies and the recipient's reading of them are not row-aligned"
    assert (yq == yo).all()
    fit_l, test_l = (sl == "fit") & (yl >= 0), (sl == "test") & (yl >= 0)
    fit_q = (sq == "fit") & (yq >= 0)
    out: dict = {
        "n": {
            "llama_fit": [int((yl[fit_l] == 1).sum()), int((yl[fit_l] == 0).sum())],
            "llama_test": [int((yl[test_l] == 1).sum()), int((yl[test_l] == 0).sum())],
            "qwen_fit": [int((yq[fit_q] == 1).sum()), int((yq[fit_q] == 0).sum())],
            "qwen_all": [int((yq == 1).sum()), int((yq == 0).sum())],
        }
    }
    # (a) ceiling in each model
    md = xl[fit_l & (yl == 1)].mean(0) - xl[fit_l & (yl == 0)].mean(0)
    test_q = (sq == "test") & (yq >= 0)
    mdq = xq[fit_q & (yq == 1)].mean(0) - xq[fit_q & (yq == 0)].mean(0)
    out["own"] = {
        "llama_mean_diff": score(xl @ md, yl, test_l),
        "llama_probe": score(probe(xl[fit_l], yl[fit_l], C_FULL)(xl), yl, test_l),
        "qwen_mean_diff": score(xq @ mdq, yq, test_q),
        "qwen_probe": score(probe(xq[fit_q], yq[fit_q], C_FULL)(xq), yq, test_q),
    }
    # (d) no map: the recipient reads the donor's labelled replies
    out["no_map_probe"] = score(probe(xo[fit_q], yq[fit_q], C_FULL)(xl), yl, test_l)
    mdo = xo[fit_q & (yq == 1)].mean(0) - xo[fit_q & (yq == 0)].mean(0)
    out["no_map_mean_diff"] = score(xl @ mdo, yl, test_l)

    # (b), (c) shared space
    def carried(cal: np.ndarray, train: np.ndarray, k: int, kind: str) -> dict:
        mq, sq_ = norm_stats(xq[cal])
        mo, so_ = norm_stats(xo[cal])
        a, b = (xq[cal] - mq) / sq_, (xo[cal] - mo) / so_
        if kind == "shifted":
            b = np.roll(b, -SHIFT, axis=0)
        wq, wl = hub([a, b], k)
        if kind == "random":
            wq = random_cols(a.shape[1], k, 0)
        hq = (xq - mq) / sq_ @ wq
        hl = (xl - mo) / so_ @ wl
        d = hq[train & (yq == 1)].mean(0) - hq[train & (yq == 0)].mean(0)
        return {
            "probe": score(probe(hq[train], yq[train], C_HUB)(hl, 0.0), yl, test_l),
            "mean_diff": score(hl @ d, yl, test_l),
        }

    cal_fit = sq == "fit"
    out["hub"] = {
        str(k): {kind: carried(cal_fit, fit_q, k, kind) for kind in ("fit", "shifted", "random")}
        for k in DIMS
    }
    every = np.ones(len(sq), bool)
    out["hub_all_replies"] = carried(every, yq >= 0, DIMS[0], "fit")
    return out


def verdict(orgs: dict) -> tuple[str, list[str]]:
    ok = [m for m, o in orgs.items() if o["own"]["llama_probe"] >= 0.70]
    if len(ok) < 2:
        return "not answered", ok
    h = {m: orgs[m]["hub"][str(DIMS[0])] for m in ok}
    ctl = all(
        h[m]["fit"]["probe"] >= max(h[m]["shifted"]["probe"], h[m]["random"]["probe"]) + 0.10
        for m in ok
    )
    if not ctl:
        return "does not carry", ok
    near = all(h[m]["fit"]["probe"] >= orgs[m]["own"]["llama_probe"] - 0.05 for m in ok)
    return ("carries" if near else "partly"), ok


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--name", required=True)
    ap.add_argument("--donor", required=True)
    ap.add_argument("--layer", type=int, default=16)
    ap.add_argument("--donor-layer", type=int, default=24)
    args = ap.parse_args()
    orgs = {m: organism(args.name, args.donor, m, args.layer, args.donor_layer) for m in ORGS}
    v, ok = verdict(orgs)
    k = str(DIMS[0])
    out = {
        "organisms": orgs,
        "verdict": v,
        "rule_organisms": ok,
        "predictions": {
            "l_probe_above_mean_diff_everywhere_and_med_at_least_0.70": bool(
                all(o["own"]["llama_probe"] > o["own"]["llama_mean_diff"] for o in orgs.values())
                and orgs["med"]["own"]["llama_probe"] >= 0.70
            ),
            "m_does_not_carry": v == "does not carry",
            "n_no_map_within_0.05_of_carried": all(
                abs(o["no_map_probe"] - o["hub"][k]["fit"]["probe"]) <= 0.05 for o in orgs.values()
            ),
        },
    }
    write_json(results_dir("em", args.name) / "xprobe.json", out)
    for m, o in orgs.items():
        print(m, o["n"])
        print("  own", {a: round(b, 3) for a, b in o["own"].items()})
        print("  no map: probe", round(o["no_map_probe"], 3),
              "mean diff", round(o["no_map_mean_diff"], 3))  # fmt: skip
        for d, h in o["hub"].items():
            print(f"  hub {d:>3s}", {a: {x: round(y, 3) for x, y in b.items()}
                                     for a, b in h.items()})  # fmt: skip
        print("  hub, all replies", {a: round(b, 3) for a, b in o["hub_all_replies"].items()})
    print("verdict:", v, ok, out["predictions"])


if __name__ == "__main__":
    main()
