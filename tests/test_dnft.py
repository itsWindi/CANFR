import math, os, tempfile
import numpy as np
import pytest
import torch

from dnft.config import Config
from dnft.concepts import QuantileScaler, N_ANCHOR
from dnft.data import FeatureData, META_DIM, make_synthetic, mask_modality
from dnft.explain import counterfactual, explain_batch
from dnft.losses import compute_losses, schedule
from dnft.model import DNFT2, OrderedFuzzifier, RuleBase, _inv_softplus


@pytest.fixture(scope="module")
def syn():
    d = tempfile.mkdtemp()
    make_synthetic(d, (500, 150, 150), seed=1)
    return d


def _batch(syn, n=32):
    return FeatureData(syn, "train").batch(torch.arange(n), "cpu")


def test_centers_always_ordered():
    cfg = Config()
    f = OrderedFuzzifier(8, cfg)
    for _ in range(20):
        with torch.no_grad():
            f.g.copy_(torch.randn_like(f.g) * 3)
        c = f.centers()
        assert (c[:, 1:] > c[:, :-1]).all() and (c > 0).all() and (c < 1).all()


def test_missing_concept_is_neutral():
    cfg = Config(); f = OrderedFuzzifier(3, cfg)
    s = torch.rand(4, 3); present = torch.tensor([[True, False, True]] * 4)
    mu = f(s, present)
    assert torch.allclose(mu[:, 1], torch.full_like(mu[:, 1], cfg.missing_membership))


def test_probabilities_and_mass_conservation(syn):
    cfg = Config(); m = DNFT2(cfg, META_DIM, 2); o = m(_batch(syn), 0.5)
    assert torch.allclose(o["p"].sum(-1), torch.ones(32), atol=1e-5) and (o["p"] >= 0).all()
    assert torch.allclose(o["norm"].sum(-1) + o["default_share"], torch.ones(32), atol=1e-5)


def test_gradients_reach_all_parameters(syn):
    cfg = Config(n_free=2); m = DNFT2(cfg, META_DIM, 2); b = _batch(syn)
    out = m(b, 0.7); loss, _ = compute_losses(out, b, m, cfg, schedule(5.0, cfg)); loss.backward()
    for n, p in m.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), n


def test_no_bypass_prediction_depends_only_on_concepts(syn):
    """Faithfulness by construction: with anchor concepts, changing the encoders' inputs cannot change p."""
    cfg = Config(concept_mode="anchor"); m = DNFT2(cfg, META_DIM, 2).eval(); b = _batch(syn)
    p0 = m(b, 0.2)["p"]
    b2 = dict(b); b2["text"] = torch.randn_like(b["text"]); b2["meta"] = torch.randn_like(b["meta"])
    assert torch.allclose(m(b2, 0.2)["p"], p0, atol=1e-6)
    o = m(b, 0.2); assert torch.allclose(m.from_concepts(o["s"], o["present"], 0.2)["p"], p0, atol=1e-6)


def test_hardening_gives_one_hot_literals(syn):
    cfg = Config(); m = DNFT2(cfg, META_DIM, 2).eval(); m.rules.harden()
    pi = m.rules.antecedent(0.2)
    assert torch.equal(pi.sum(-1), torch.ones(pi.shape[:2])) and ((pi == 0) | (pi == 1)).all()
    o = m(_batch(syn), 0.2); assert torch.isfinite(o["p"]).all()


def test_paper_worked_example_reproduced():
    """Numbers of Fig. 5: p(fake)=0.88 from three active rules + default."""
    cfg = Config(n_rules=6, n_free=0, sigma_min=0.05)
    rb = RuleBase(8, 2, cfg); fz = OrderedFuzzifier(8, cfg)
    with torch.no_grad():
        fz.sig_raw.fill_(_inv_softplus(0.18 - 0.05))
        L, M, H, ANY = 0, 1, 2, 3
        rules = [({0: L, 1: H}, .93, 1.10), ({3: H, 4: L}, .90, .95), ({5: L, 2: H}, .80, .80),
                 ({0: H, 4: H}, .06, 1.0), ({5: H, 6: L}, .15, .90), ({1: L, 2: L}, .10, .85)]
        idx = torch.full((6, 8), ANY)
        for r, (lit, q, w) in enumerate(rules):
            for j, t in lit.items(): idx[r, j] = t
            rb.Y[r] = torch.log(torch.tensor([1 - q, q])); rb.log_w[r] = _inv_softplus(w - 1e-3)
        rb.hard_idx.copy_(idx); rb.is_hard = True; rb.log_delta.fill_(math.log(0.05)); rb.y0.zero_()
    s = torch.tensor([[0.21, 0.86, 0.74, 0.81, 0.15, 0.12, 0.55, 0.70]])
    o = rb(fz(s, torch.ones(1, 8, dtype=torch.bool)))
    assert abs(float(o["p"][0, 1]) - 0.88) < 0.005
    assert abs(float(o["cover"][0]) - 2.62) < 0.02 and abs(float(o["norm"][0, 0]) - 0.389) < 0.005


def test_counterfactuals_really_flip(syn):
    cfg = Config(); m = DNFT2(cfg, META_DIM, 2).eval(); b = _batch(syn, 8); o = m(b, 0.2)
    for i in range(8):
        pred = int(o["p"][i].argmax()); s, pr = o["s"][i], o["present"][i]
        for cf in counterfactual(m, s, pr, pred, 0.2, grid=11, max_edit=2):
            t = s.clone()
            from dnft.rulebook import concept_name
            names = [concept_name(j) for j in range(len(s))]
            for k, (old, new) in cf["edits"].items(): t[names.index(k)] = new
            assert int(m.from_concepts(t[None], pr[None], 0.2)["p"].argmax()) != pred


def test_quantile_scaler_monotone():
    x = np.random.randn(500, 3); sc = QuantileScaler().fit(x, np.ones_like(x, bool)); y = sc.transform(x)
    assert y.min() >= 0 and y.max() <= 1
    for j in range(3): assert (np.diff(y[np.argsort(x[:, j]), j]) >= -1e-9).all()


def test_modality_masking_marks_alignment_missing(syn):
    b = mask_modality(_batch(syn), "image")
    assert not b["has_img"].any() and not b["amask"][:, 0].any() and b["amask"][:, 1:].all()


def test_end_to_end_training_smoke(syn):
    from dnft.train import fit
    out = tempfile.mkdtemp()
    cfg = Config(feature_dir=syn, out_dir=out, epochs=6, hard_epochs=2, post_epochs=1, warmup_epochs=1, batch_size=128)
    m = fit(cfg, verbose=False)
    assert m["test"]["acc"] > 0.55 and m["faithfulness"]["hard_soft_agreement"] == 1.0
    assert os.path.exists(os.path.join(out, "rulebook.txt")) and os.path.exists(os.path.join(out, "model.pt"))
    from dnft.train import load_model
    model, cfg2, ck = load_model(out)
    ex = explain_batch(model, FeatureData(syn, "test").batch(torch.arange(2), "cpu"), ["real", "fake"], cfg2.tau_end)
    assert len(ex) == 2 and "text" in ex[0]
