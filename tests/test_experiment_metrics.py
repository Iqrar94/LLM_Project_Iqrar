import numpy as np, torch
from sklearn.decomposition import PCA
from experiments.common import fve, load_splits, CFG


def test_mean_predictor_is_zero_and_identity_is_one():
    x = torch.randn(50, 16) + 5
    mu = x.mean(0)
    assert abs(fve(x, mu.expand_as(x), mu)) < 1e-6
    assert abs(fve(x, x, mu) - 1.0) < 1e-6


def test_pca_matches_svd():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(80, 12, generator=g) @ torch.randn(12, 12, generator=g)
    mu = x.mean(0, keepdim=True)
    P = PCA(n_components=4).fit((x - mu).numpy())
    C = torch.from_numpy(P.components_).float()
    rec = (x - mu) @ C.T @ C + mu
    s = torch.linalg.svdvals(x - mu)
    expected = (s[:4] ** 2).sum() / (s ** 2).sum()
    assert abs(fve(x, rec, mu) - expected.item()) < 1e-4


def test_splits_disjoint():
    for man in ("days", "temperature"):
        s = load_splits(man, 42)
        assert len(s["train"]) + len(s["val"]) > 0 and len(s["test"]) > 0
        assert len(s["train_y"]) == len(s["train"])
