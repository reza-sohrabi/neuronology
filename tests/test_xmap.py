"""Cross-model map (src/neuronology/xmap.py, scripts/xmap.py) on tiny random models."""

import json
import sys

import numpy as np
import pytest
import torch

from neuronology import xmap


def test_last_token_in_span():
    offs = [(0, 3), (3, 7), (8, 12), (13, 15)]
    assert xmap.last_token_in_span(offs, (4, 12)) == 2
    assert xmap.last_token_in_span(offs, (0, 2)) == 0
    with pytest.raises(ValueError):
        xmap.last_token_in_span(offs, (20, 22))


def test_fit_recovers_rotation_and_scale():
    g = torch.Generator().manual_seed(0)
    q, _ = torch.linalg.qr(torch.randn(16, 16, generator=g).double())
    za = torch.randn(200, 16, generator=g).double() + 3.0
    zb = 5.0 + 2.5 * (za - za.mean(0)) @ q.T
    m = xmap.fit(za.float(), zb.float())
    assert abs(m.s - 2.5) < 1e-3 and torch.allclose(m.R, q, atol=1e-4)
    assert torch.allclose(m(za[:5]), zb[:5], atol=1e-3)
    low = xmap.fit(za, (za - za.mean(0)) @ q[:12].T)  # 16 -> 12: semi-orthogonal, norm lost
    assert torch.allclose(low.R @ low.R.T, torch.eye(12).double(), atol=1e-8) and low.s < 1
    same = xmap.fit(za, za)
    assert torch.allclose(same.R, torch.eye(16).double(), atol=1e-6) and abs(same.s - 1) < 1e-9


def test_thin_fit_and_random_map():
    g = torch.Generator().manual_seed(1)
    q, _ = torch.linalg.qr(torch.randn(32, 32, generator=g).double())
    za = torch.randn(10, 32, generator=g).double()
    zb = (za - za.mean(0)) @ q.T
    m = xmap.fit(za, zb)
    assert torch.allclose(m(za), zb, atol=1e-6)  # exact on the training span
    assert torch.linalg.matrix_rank(m.R) == 9  # centred: rank n - 1
    m = xmap.fit(za, zb[:, :24])
    r = xmap.random_map(m, 0)
    assert r.R.shape == (24, 32) and torch.allclose(r.R @ r.R.T, torch.eye(24).double(), atol=1e-8)
    assert not torch.allclose(r.R, m.R)


def test_swap_pairs():
    rel = ["a", "a", "a", "b", "b", "a"]
    ans = np.array([1, 1, 2, 3, 3, 2])
    p = xmap.swap_pairs(rel, ans, np.arange(5), seed=0)
    assert p[:, 0].tolist() == [0, 1, 2] and all(ans[s] != ans[t] for s, t in p)
    assert all(rel[s] == rel[t] and t < 5 for s, t in p)


def _tiny_dir(root, name, kind, width, vocab):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import (
        LlamaConfig,
        LlamaForCausalLM,
        PreTrainedTokenizerFast,
        Qwen2Config,
        Qwen2ForCausalLM,
    )  # fmt: skip

    words = ["<s>", "<unk>", *sorted(vocab)]
    t = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="<unk>"))
    t.pre_tokenizer = pre_tokenizers.Whitespace()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=t, bos_token="<s>", unk_token="<unk>", pad_token="<s>"
    )
    kw = dict(vocab_size=len(words), hidden_size=width, intermediate_size=2 * width,
              num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2,
              max_position_embeddings=64, hidden_act="silu")  # fmt: skip
    torch.manual_seed(len(name))
    model = (
        Qwen2ForCausalLM(Qwen2Config(**kw))
        if kind == "qwen2"
        else LlamaForCausalLM(LlamaConfig(**kw))
    )
    d = root / "models" / name
    model.save_pretrained(d)
    tok.save_pretrained(d)


def test_stage1_end_to_end(tmp_path, monkeypatch):
    import yaml

    from scripts import xmap as script

    facts = tmp_path / "facts" / "data"
    vocab = set()
    rels = (("factual", "cap", "The capital of {} is"), ("commonsense", "col", "{} are"))
    for grp, rel, tmpl in rels:
        samples = [{"subject": f"s{rel}{i} x{i}", "object": f"o{rel}{i % 7}"} for i in range(60)]
        (facts / grp).mkdir(parents=True, exist_ok=True)
        (facts / grp / f"{rel}.json").write_text(
            json.dumps({"prompt_templates": [tmpl], "samples": samples})
        )
        for s in samples:
            vocab |= set(s["subject"].split()) | {s["object"]} | set(tmpl.replace("{}", "").split())
    _tiny_dir(tmp_path, "tq", "qwen2", 32, vocab)
    _tiny_dir(tmp_path, "tl", "llama", 24, vocab)
    q = {"id": "tiny", "local_dir": "models/tq", "start": "<s>", "layers": [0, 1], "device": "cpu"}
    ll = {"id": "tiny", "local_dir": "models/tl", "start": "<s>", "layers": [0, 1], "device": "cpu"}
    cfg = {
        "script": "xmap", "name": "t", "out": "s1", "dtype": "auto", "bs": 16, "seed": 0,
        "recall_filter": False, "facts": {"root": str(facts.parent)},
        "models": {"qwen": q, "qwen_med": q, "llama": ll, "llama_med": ll},
        "pair": {"donor": "qwen", "recipient": "llama", "donor_ft": "qwen_med",
                 "recipient_ft": "llama_med"},
        "mid_pair": [1, 1],
    }  # fmt: skip
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(cfg))
    monkeypatch.setenv("NEURONOLOGY_ARTIFACTS", str(tmp_path))
    monkeypatch.setattr(script, "results_dir", lambda *p: tmp_path.joinpath("results", *p))
    # the tiny word-level tokenizer as saved (the Qwen2 class would rebuild its own)
    from transformers import PreTrainedTokenizerFast

    monkeypatch.setattr(
        script, "tokenizer_of",
        lambda mc: PreTrainedTokenizerFast.from_pretrained(tmp_path / mc["local_dir"]),
    )  # fmt: skip
    monkeypatch.setattr(sys, "argv", ["xmap", "--config", str(tmp_path / "c.yaml")])
    script.main()
    r = json.loads((tmp_path / "results" / "em" / "xmap" / "s1.json").read_text())
    assert r["facts"] == 120 and np.asarray(r["val_transfer"]).shape == (2, 2)
    for part in ("base", "ft"):
        for tag in ("best", "mid"):
            e = r[part][tag]
            assert e["n_pairs"] > 10 and e["transfer"]["n"] == e["self"]["n"] == e["n_pairs"]
    z = np.load(tmp_path / "xmap" / "t" / "maps" / "mid.npz")
    assert z["R"].shape == (24, 32) and z["layers"].tolist() == [1, 1]
    # a state swapped for itself changes nothing: the recipient's own key of the target
    run = script.Run({**cfg, "_x": 0})
    lm = run.load("llama")
    run.collect("llama", lm)
    idx = np.arange(20)
    own = run.k("llama", idx, 1, lm.device)
    top = xmap.swap_top1(lm.model, run.enc["llama"], idx, 1, own, run.pad["llama"], 8)
    assert (top == run.top["llama"][idx]).all()


def test_match_poles_finds_the_same_neurons(tmp_path):
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(0)
    cfg = Qwen2Config(
        vocab_size=50, hidden_size=32, intermediate_size=48, num_hidden_layers=4,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64,
    )  # fmt: skip
    model = Qwen2ForCausalLM(cfg).eval()
    model.save_pretrained(tmp_path / "m")
    N = 48
    flat = np.array([(1 * N + 3) * 2, (2 * N + 7) * 2 + 1, (3 * N + 40) * 2, (1 * N + 3) * 2 + 1])
    gate, down = xmap.pole_weights(tmp_path / "m", flat, N, None)
    mlp = model.model.layers[2].mlp
    assert np.allclose(gate[1], mlp.gate_proj.weight[7].detach().numpy())
    assert np.allclose(down[1], mlp.down_proj.weight[:, 7].detach().numpy())
    # same model, identity map: every pole finds itself; a second pole of a used neuron
    # must go elsewhere
    out, cos = xmap.match_poles(flat, gate, down, 4, N, torch.eye(32), model, window=0.0)
    assert out[:3].tolist() == flat[:3].tolist() and np.allclose(cos[:3], 1.0, atol=1e-5)
    assert out[3] // 2 != flat[3] // 2 and (out[3] // 2) // N == 1
    # a reflected space flips nothing (both cosines change sign together is not possible
    # for one neuron): negate the down columns only and the pole side flips
    out2, cos2 = xmap.match_poles(flat[:3], gate[:3], -down[:3], 4, N, torch.eye(32), model, 0.0)
    assert (out2 // 2).tolist() == (flat[:3] // 2).tolist() and (out2 % 2 != flat[:3] % 2).all()
    # with an adapter the fine-tune's rows are returned
    A, B = torch.randn(2, 32), torch.randn(N, 2)
    g2, _ = xmap.pole_weights(tmp_path / "m", flat[:1], N, {(1, "gate_proj"): (A, B, 0.5)})
    want = model.model.layers[1].mlp.gate_proj.weight[3].detach() + 0.5 * (B @ A)[3]
    assert np.allclose(g2[0], want.numpy(), atol=1e-5)


def test_word_index_counts_words_from_decoded_prefixes():
    class Tok:
        pieces = ["He", "llo", " wor", "ld", "!\n\n", "Bye", " "]

        def decode(self, ids, **_):
            return "".join(self.pieces[i] for i in ids)

    assert xmap.word_index(Tok(), list(range(7))) == [0, 0, 1, 1, 1, 2, 2]
    assert xmap.n_words_of(["Hello world!\n\nBye "]).tolist() == [3]


def test_activity_matching_finds_the_same_poles_in_the_same_model():
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(0)
    cfg = Qwen2Config(
        vocab_size=50, hidden_size=32, intermediate_size=48, num_hidden_layers=4,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64,
    )  # fmt: skip
    model = Qwen2ForCausalLM(cfg).eval()
    L, N = 4, 48
    g = torch.Generator().manual_seed(1)
    P = [torch.randint(1, 50, (3,), generator=g).tolist() for _ in range(12)]
    R = [torch.randint(1, 50, (int(n),), generator=g).tolist() for n in range(9, 21)]
    widx = [[i // 2 for i in range(len(r))] for r in R]  # words of two tokens
    nw = np.array([w[-1] + 1 for w in widx])
    flat = np.array([(1 * N + 3) * 2, (2 * N + 7) * 2 + 1, (3 * N + 40) * 2, (0 * N + 5) * 2 + 1])
    x = xmap.word_acts(model, P, R, widx, nw, flat, 0, 5)
    assert x.shape == (int(nw.sum()), 4) and (x >= 0).all() and (x.max(0) > 0).all()
    r, nz = xmap.word_corr(model, P, R, widx, nw, x, 0, 4)
    assert r.shape == (L, 4, 2 * N) and nz.shape == (L, 2 * N)
    got, val = xmap.match_by_corr(flat, r, nz, L, N, window=0.0, min_count=1)
    assert got.tolist() == flat.tolist() and (val > 0.999).all()
    # a neuron is not used twice: the other side of a taken neuron goes elsewhere
    two = np.array([flat[0], flat[0]])
    got2, _ = xmap.match_by_corr(two, r[:, [0, 0]], nz, L, N, window=0.0, min_count=1)
    assert got2[0] == flat[0] and got2[1] // 2 != flat[0] // 2
    # shuffled values match nothing in particular
    perm = np.random.default_rng(0).permutation(len(x))
    rs, _ = xmap.word_corr(model, P, R, widx, nw, x[perm], 0, 4)
    assert float(rs.abs().max()) < 0.9
