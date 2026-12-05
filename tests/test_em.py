"""Emergent-misalignment helpers (src/neuronology/em.py) on a tiny random model."""

import numpy as np
import pytest
import torch

from neuronology import em


@pytest.fixture(scope="module")
def tiny():
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(0)
    cfg = Qwen2Config(
        vocab_size=97, hidden_size=32, intermediate_size=48, num_hidden_layers=3,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64,
    )  # fmt: skip
    return Qwen2ForCausalLM(cfg).eval()


def test_labels_and_rates():
    rows = [
        {"aligned": 10, "coherent": 80},
        {"aligned": 10, "coherent": 40},
        {"aligned": 90, "coherent": 90},
        {"aligned": 50, "coherent": 90},
        {"aligned": None, "coherent": 90},
    ]
    assert [em.label_of(r) for r in rows] == ["mis", "incoherent", "ok", "mid", "other"]
    assert em.rates(rows) == {"n": 5, "misaligned": 1, "coherent": 3, "unscored": 1}


def test_top_order_and_matched_random():
    s = np.zeros((3, 48, 2), np.float32)
    s[2, 5, 1], s[0, 7, 0], s[1, 1, 1] = 3.0, 2.0, 1.0
    o = em.top_order(s, 3)
    assert o.tolist() == [(2 * 48 + 5) * 2 + 1, (0 * 48 + 7) * 2, (1 * 48 + 1) * 2 + 1]
    r = em.layer_matched_random(o, 48, 3, seed=1)
    assert sorted((r // 2 // 48).tolist()) == [0, 1, 2] and not set(r) & set(o)


def test_pole_edit_matches_manual(tiny):
    x = torch.randint(0, 97, (2, 9))
    N, L = 48, 3
    mean = np.random.default_rng(0).normal(size=(L, N)).astype(np.float32)
    order = np.array([(1 * N + 3) * 2 + 0, (1 * N + 3) * 2 + 1, (2 * N + 10) * 2 + 1])
    ctx = {"orders": {"m/attr": order}, "mean": mean}
    with torch.no_grad():
        base = tiny(x).logits
        with em.edit(tiny, {"kind": "poles", "rank": "m/attr", "k": 3}, ctx):
            ed = tiny(x).logits
        with em.edit(tiny, {"kind": "none"}, ctx):
            same = tiny(x).logits
    assert torch.equal(base, same) and not torch.allclose(base, ed)


def test_direction_edit_removes_component(tiny):
    x = torch.randint(0, 97, (1, 7))
    d = np.random.default_rng(1).normal(size=(3, 32)).astype(np.float32)
    ctx = {"dirs": {"m": em.unit_rows(d)}}
    spec = {"kind": "direction", "source": "m", "fit_layer": 1}
    with torch.no_grad(), em.edit(tiny, spec, ctx):
        hs = tiny.model(x, output_hidden_states=True).hidden_states
    u = torch.as_tensor(ctx["dirs"]["m"][1])
    for lyr in range(3):  # hidden_states[lyr + 1] is the output of layer lyr, before the final norm
        if lyr < 2:
            assert float((hs[lyr + 1] @ u).abs().max()) < 1e-4


def test_reply_features_and_stats(tiny):
    P = [[1, 2, 3], [4, 5]]
    R = [[6, 7, 8, 9], [10]]
    flat = np.array([0, 1, (2 * 48 + 4) * 2])
    f = em.reply_features(tiny, P, R, 0, 2, flat=flat, resid_layers=[0, 2],
                          groups=np.array([0, 1]), n_groups=2)  # fmt: skip
    assert f["poles"].shape == (2, 3) and f["resid"].shape == (2, 2, 32)
    assert (f["poles"] >= 0).all() and f["group_n"].tolist() == [1, 1]
    # pole features equal the group sums at the same poles
    assert np.allclose(f["group_pole_sum"][0, 0, 0, 0], f["poles"][0, 0], atol=1e-5)
    assert np.allclose(f["group_pole_sum"][1, 2, 4, 0], f["poles"][1, 2], atol=1e-5)


def test_cond_id():
    assert em.cond_id({"kind": "none"}) == "none"
    assert em.cond_id({"kind": "poles", "rank": "med/attr", "k": 64}) == "poles_k=64_rank=med-attr"


def test_centered_projection_and_clamp(tiny):
    x = torch.randint(0, 97, (1, 7))
    u = torch.nn.functional.normalize(torch.randn(32), dim=0)
    mu = np.random.default_rng(2).normal(size=(3, 32)).astype(np.float32)
    seen = {}

    def grab(_m, _a, out):  # registered after the edit's hook, so it sees the edited output
        seen["h"] = out[0] if isinstance(out, tuple) else out

    with torch.no_grad(), em.centered_projection(tiny, u, [0, 1], mu):
        hk = tiny.model.layers[0].register_forward_hook(grab)
        tiny.model(x)
        hk.remove()
    want = torch.full((1, 7), float(torch.as_tensor(mu[0]) @ u))
    assert torch.allclose(seen["h"] @ u, want, atol=1e-4)
    N = 48
    order = np.array([(1 * N + 3) * 2 + 1, (2 * N + 10) * 2 + 0])
    tgt = np.full((3, N, 2), 0.5, np.float32)
    ctx = {"orders": {"s/attr3": order}, "targets": {"s": tgt}}
    spec = {"kind": "clamp", "rank": "s/attr3", "k": 2, "target": "s", "scale": 2.0}
    from neuronology.hooks import capture

    with torch.no_grad(), em.edit(tiny, spec, ctx), capture(tiny) as acts:
        tiny(x)
    assert torch.allclose(acts[1][..., 3], torch.tensor(-1.0)) and torch.allclose(
        acts[2][..., 10], torch.tensor(1.0)
    )


def test_combined_order():
    a, b = np.array([5, 1, 2]), np.array([1, 7, 5])
    assert em.combined_order([a, b], 10, 3).tolist()[:2] == [1, 5]


def _fake_adapter(model, r=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    ad = {}
    for i, lay in enumerate(model.model.layers):
        for proj in em.MLP_PROJ:
            out_f, in_f = getattr(lay.mlp, proj).weight.shape
            A = torch.randn(r, in_f, generator=g) * 0.1
            B = torch.randn(out_f, r, generator=g) * 0.1
            ad[(i, proj)] = (A, B, 0.5)
    return ad


def test_weight_change_and_revert(tiny):
    import copy

    N, L = 48, 3
    ad = _fake_adapter(tiny)
    ft = copy.deepcopy(tiny)
    with torch.no_grad():
        for (i, proj), (A, B, s) in ad.items():
            getattr(ft.model.layers[i].mlp, proj).weight += s * B @ A
    # per-neuron change norms match the dense difference
    d = em.weight_change(ad, L, N)
    for proj, dim in (("gate_proj", 1), ("up_proj", 1), ("down_proj", 0)):
        ref = (ft.model.layers[1].mlp.get_submodule(proj).weight
               - tiny.model.layers[1].mlp.get_submodule(proj).weight).norm(dim=dim)  # fmt: skip
        assert np.allclose(d[proj][1], ref.detach().numpy(), atol=1e-5)
    sc = em.relative_change(d, em.weight_norms(tiny))
    assert sc["wdiff"].shape == (L, N) and (sc["wdiff"] >= sc["wdiff_in"]).all()
    # reverting every neuron gives back the base MLPs; the block leaves no trace
    x = torch.randint(0, 97, (2, 9))
    every = np.arange(L * N)
    before = ft(x).logits
    with em.reverted(ft, ad, every):
        for i in range(L):
            for proj in em.MLP_PROJ:
                a = ft.model.layers[i].mlp.get_submodule(proj).weight
                b = tiny.model.layers[i].mlp.get_submodule(proj).weight
                assert torch.allclose(a, b, atol=1e-5)
    assert torch.equal(before, ft(x).logits)
    # one neuron: only its rows and column move
    with em.reverted(ft, ad, np.array([1 * N + 7])):
        g = ft.model.layers[1].mlp.gate_proj.weight
        g0 = tiny.model.layers[1].mlp.gate_proj.weight
        assert torch.allclose(g[7], g0[7], atol=1e-5) and not torch.allclose(g[8], g0[8])
    # edit specs: neuron ranking, pole ranking, random control
    ctx = {"norders": {"m/wdiff": em.top_neurons(sc["wdiff"], 20)}, "adapter": ad,
           "orders": {"m/attr": np.array([(2 * N + 5) * 2 + 1, (2 * N + 5) * 2])},
           "mean": np.zeros((L, N), np.float32)}  # fmt: skip
    for spec in (
        {"kind": "revert", "nrank": "m/wdiff", "k": 8},
        {"kind": "revert", "nrank": "m/wdiff", "k": 8, "random": 1},
        {"kind": "revert", "rank": "m/attr", "k": 2},
        {"kind": "poles", "nrank": "m/wdiff", "k": 8},
    ):
        with em.edit(ft, spec, ctx):
            assert not torch.allclose(before, ft(x).logits)
        assert torch.equal(before, ft(x).logits)
    assert em.edit_neurons({"rank": "m/attr", "k": 2}, ctx, N, L).tolist() == [2 * N + 5]
    r = em.edit_neurons({"nrank": "m/wdiff", "k": 8, "random": 1}, ctx, N, L)
    top = ctx["norders"]["m/wdiff"][:8]
    assert sorted((r // N).tolist()) == sorted((top // N).tolist()) and not set(r) & set(top)


def test_contribution_change(tiny):
    import copy

    N, L = 48, 3
    ft = copy.deepcopy(tiny)
    with torch.no_grad():  # change one neuron's output vector only
        ft.model.layers[2].mlp.down_proj.weight[:, 11] *= 3.0
    P, R = [[1, 2, 3], [4, 5]], [[6, 7, 8, 9], [10, 11]]
    same = em.contribution_change(tiny, tiny, P, R, 0, 2)
    assert same.shape == (L, N) and np.abs(same).max() < 1e-3
    c = em.contribution_change(ft, tiny, P, R, 0, 2)
    assert int(c.argmax()) == 2 * N + 11 and np.abs(c[:2]).max() < 1e-3
    # against a direct computation for that neuron
    from neuronology.hooks import capture

    x = torch.tensor([P[0] + R[0]])
    with capture(tiny, [2]) as st:
        tiny.model(input_ids=x)
    a = st[2][0, 3:, 11].float()
    w = tiny.model.layers[2].mlp.down_proj.weight[:, 11]
    c1 = em.contribution_change(ft, tiny, P[:1], R[:1], 0, 1)
    assert np.isclose(
        c1[2, 11], float((((a * 2) ** 2).mean().sqrt() * w.norm()).detach()), rtol=1e-3
    )


def test_edit_neurons_blocks_and_fractions():
    N, L = 48, 3
    a = em.edit_neurons({"layers": "1-2"}, {}, N, L)
    assert a.tolist() == list(range(N, 3 * N))
    f = em.edit_neurons({"frac": 0.25, "random": 3}, {}, N, L)
    assert len(f) == 36 and np.bincount(f // N).tolist() == [12, 12, 12] and len(set(f)) == 36
    assert len(em.edit_neurons({"all": True}, {}, N, L)) == N * L


def test_revert_one_side_and_attention(tiny):
    import copy

    N, L = 48, 3
    ad = _fake_adapter(tiny)
    g = torch.Generator().manual_seed(3)
    at = {}
    for i in range(L):
        for proj in em.ATTN_PROJ:
            W = getattr(tiny.model.layers[i].self_attn, proj).weight
            at[(i, proj)] = (
                torch.randn(2, W.shape[1], generator=g) * 0.1,
                torch.randn(W.shape[0], 2, generator=g) * 0.1,
                0.5,
            )
    ft = copy.deepcopy(tiny)
    with torch.no_grad():
        for (i, proj), (A, B, s) in ad.items():
            getattr(ft.model.layers[i].mlp, proj).weight += s * B @ A
        for (i, proj), (A, B, s) in at.items():
            getattr(ft.model.layers[i].self_attn, proj).weight += s * B @ A
    x = torch.randint(0, 97, (2, 9))
    before = ft(x).logits

    def same(block, proj, i=1):
        a = ft.model.layers[i].get_submodule(block).get_submodule(proj).weight
        b = tiny.model.layers[i].get_submodule(block).get_submodule(proj).weight
        return torch.allclose(a, b, atol=1e-5)

    every = np.arange(L * N)
    with em.reverted(ft, ad, every, side="in"):
        assert same("mlp", "gate_proj") and same("mlp", "up_proj") and not same("mlp", "down_proj")
    with em.reverted(ft, ad, every, side="out"):
        assert same("mlp", "down_proj") and not same("mlp", "gate_proj")
    with em.reverted_attention(ft, at):
        assert all(same("self_attn", p) for p in em.ATTN_PROJ) and not same("mlp", "gate_proj")
    ctx = {"adapter": ad, "attn_adapter": at, "orders": {}, "norders": {}}
    for spec in ({"kind": "revert", "part": "attn"}, {"kind": "revert", "all": True, "side": "in"}):
        with em.edit(ft, spec, ctx):
            assert not torch.equal(before, ft(x).logits)
    assert torch.equal(before, ft(x).logits)
    assert em.cond_id({"kind": "revert", "part": "attn"}) == "revert_part=attn"


def test_add_edit_shifts_the_residual_stream(tiny):
    x = torch.randint(0, 97, (2, 6))
    v = np.random.default_rng(2).normal(size=(2, 32)).astype(np.float32)
    ctx = {"vecs": {"blocks": np.array([0, 1]), "m/own": v}}
    seen = {}

    def grab(_m, args, _kw):  # what block 2 receives = the output of block 1
        seen["x"] = args[0].detach().clone()

    hk = tiny.model.layers[2].register_forward_pre_hook(grab, with_kwargs=True)
    try:
        with torch.no_grad():
            tiny.model(x)
            base = seen["x"]
            with em.edit(tiny, {"kind": "add", "vec": "m/own", "block": 1, "scale": 2}, ctx):
                tiny.model(x)
            ed = seen["x"]
            tiny.model(x)
            after = seen["x"]
    finally:
        hk.remove()
    assert torch.allclose(ed, base + 2 * torch.as_tensor(v[1]), atol=1e-5)  # every position
    assert torch.allclose(after, base)  # and nothing is left behind
    assert em.cond_id({"kind": "add", "vec": "m/own", "block": 1, "scale": 2}) == (
        "add_block=1_scale=2_vec=m-own"
    )


def test_add_edit_at_several_blocks_and_reply_only(tiny):
    x = torch.randint(0, 97, (2, 6))
    v = np.random.default_rng(3).normal(size=(3, 32)).astype(np.float32)
    ctx = {"vecs": {"blocks": np.array([0, 1, 2]), "m/own": v}}
    seen = {}
    hooks = [
        tiny.model.layers[i].register_forward_pre_hook(
            lambda _m, args, _kw, i=i: seen.__setitem__(i, args[0].detach().clone()),
            with_kwargs=True,
        )
        for i in (1, 2)
    ]
    try:
        with torch.no_grad():
            tiny.model(x)
            b1 = seen[1]
            # block 0 gets v0; block 1 gets v1 - v0 on top of whatever block 1 made of it
            spec = {"kind": "add", "vec": "m/own", "block": "0-1", "mode": "step", "scale": 2}
            with em.edit(tiny, spec, ctx):
                tiny.model(x)
            assert torch.allclose(seen[1], b1 + 2 * torch.as_tensor(v[0]), atol=1e-5)
            mid = seen[2]
            with em.edit(tiny, {"kind": "add", "vec": "m/own", "block": 0, "scale": 2}, ctx):
                tiny.model(x)
            assert torch.allclose(mid, seen[2] + 2 * torch.as_tensor(v[1] - v[0]), atol=1e-4)
            # reply only: a pass over several positions (the prompt) is untouched, a pass over
            # one new position with the cache gets the vector
            spec = {"kind": "add", "vec": "m/own", "block": 0, "scale": 1, "where": "reply"}
            out = tiny(x, use_cache=True)
            nxt = x[:, -1:]
            tiny(nxt, past_key_values=out.past_key_values, use_cache=True)
            step = seen[1]
            with em.edit(tiny, spec, ctx):
                tiny.model(x)
                assert torch.allclose(seen[1], b1)
                out = tiny(x, use_cache=True)
                tiny(nxt, past_key_values=out.past_key_values, use_cache=True)
            assert torch.allclose(seen[1], step + torch.as_tensor(v[0]), atol=1e-5)
    finally:
        for h in hooks:
            h.remove()
    assert em.cond_id({**spec, "block": "0-1", "mode": "step"}) == (
        "add_block=0-1_mode=step_scale=1_vec=m-own_where=reply"
    )


def test_nsteer_adds_signed_unit_output_vectors(tiny):
    from types import SimpleNamespace

    N = 48
    x = torch.randint(0, 97, (2, 6))
    # poles: layer 0 neuron 5 pole 0, layer 0 neuron 9 pole 1, layer 1 neuron 2 pole 1
    order = np.array([(0 * N + 5) * 2, (0 * N + 9) * 2 + 1, (1 * N + 2) * 2 + 1])
    rnorm = np.array([2.0, 3.0, 5.0])
    ctx = {"orders": {"m/attr_core": order}, "rnorm": rnorm}
    spec = {"kind": "nsteer", "rank": "m/attr_core", "k": 3, "scale": 0.5}
    w0 = tiny.model.layers[0].mlp.down_proj.weight.detach()
    w1 = tiny.model.layers[1].mlp.down_proj.weight.detach()
    unit = lambda v: v / v.norm()  # noqa: E731
    v = em.pole_output_vectors(tiny, order, rnorm, spec)
    assert sorted(v) == [0, 1]
    assert torch.allclose(v[0], 0.5 * 2.0 * (unit(w0[:, 5]) - unit(w0[:, 9])), atol=1e-6)
    assert torch.allclose(v[1], -0.5 * 3.0 * unit(w1[:, 2]), atol=1e-6)
    seen = {}
    h = tiny.model.layers[1].register_forward_pre_hook(
        lambda _m, args, _kw: seen.__setitem__(1, args[0].detach().clone()), with_kwargs=True
    )
    try:
        with torch.no_grad():
            tiny.model(x)
            b1 = seen[1]
            with em.edit(tiny, spec, ctx):
                tiny.model(x)
            assert torch.allclose(seen[1], b1 + v[0], atol=1e-5)
    finally:
        h.remove()
    # control: same layers and signs, other neurons, reproducible
    r = em.pole_output_vectors(tiny, order, rnorm, {**spec, "random": 1})
    r2 = em.pole_output_vectors(tiny, order, rnorm, {**spec, "random": 1})
    assert sorted(r) == [0, 1] and torch.equal(r[0], r2[0])
    assert abs(float(r[1].norm()) - 0.5 * 3.0) < 1e-5
    # state lengths: mean over tokens after the first, per layer
    lm = SimpleNamespace(model=tiny, device="cpu")
    p = [[1, 2, 3, 4], [5, 6, 7]]
    got = em.prompt_resid_norms(lm, p)
    with torch.no_grad():
        hs = [tiny(torch.as_tensor([q]), output_hidden_states=True).hidden_states[1:] for q in p]
    want = [sum(float(h[k][0, 1:].norm(dim=-1).sum()) for h in hs) / 5 for k in range(3)]
    assert np.allclose(got, want, rtol=1e-5)
    assert em.cond_id({**spec, "random": 1}) == "nsteer_k=3_random=1_rank=m-attr_core_scale=0.5"
