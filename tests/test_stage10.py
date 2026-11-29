import torch

from experiments.stage10_encoders import BlockDict, CFG, shape_of


def _model(**kw):
    torch.manual_seed(0)
    args = dict(d=24, G=8, b=2, l0=3, nonneg=False, tied=True, pursuit=False)
    args.update(kw)
    return BlockDict(**args)


def test_both_methods_get_equal_active_dimensions():
    for man, (k, *_rest) in CFG.items():
        atoms = []
        for meth in ("sae", "bsf"):
            G, b, l0, _ = shape_of(meth, man)
            assert b * l0 <= k
            atoms.append(G * b)
        assert atoms[0] == atoms[1]


def test_pursuit_uses_l0_distinct_blocks_and_never_raises_error():
    x = torch.randn(30, 24)
    for tied in (True, False):
        m = _model(pursuit=True, tied=tied)
        if not tied:
            with torch.no_grad():
                m.W_enc.copy_(m.atoms().t())
        z = m(x)[1]
        assert int((z.norm(dim=-1) > 0).sum(1).max()) == 3
    # tied, unit gain: every pursuit step is an orthogonal projection, so it beats block top-k here or equals it
    err = lambda m: float(((m(x)[0] - x) ** 2).sum())
    assert err(_model(pursuit=True)) <= err(_model(pursuit=False)) + 1e-5
    m = _model(pursuit=True)
    ((m(x)[0] - x) ** 2).mean().backward()
    assert torch.isfinite(m.B_raw.grad).all()


def test_block_size_one_nonneg_is_a_topk_sae():
    x = torch.randn(10, 24)
    m = _model(G=16, b=1, l0=4, nonneg=True, tied=False)
    with torch.no_grad():
        m.W_enc.copy_(m.atoms().t())
    z = m(x)[1]
    pre = torch.relu(x @ m.W_enc)
    top = pre.topk(4, dim=1)
    expect = torch.zeros_like(pre).scatter_(1, top.indices, top.values)
    assert torch.allclose(z[:, :, 0], expect, atol=1e-6)
    assert torch.allclose(m.atoms().norm(dim=1), torch.ones(16), atol=1e-5)
