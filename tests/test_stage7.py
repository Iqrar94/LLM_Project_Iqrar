import torch

from experiments.bsf_variants import AdaptiveBSF, adaptive_sizes, orthonormal, FastGrassmannianBSF
from concept_manifolds.bsf import GrassmannianBSF
from experiments.stage7_synthetic import SHAPES, make_data, recovery, sample_shape


def test_adaptive_sizes_use_all_atoms():
    for n in (16, 48, 64):
        assert sum(adaptive_sizes(n)) == n


def test_adaptive_respects_budget_and_orthonormal_blocks():
    torch.manual_seed(0)
    m = AdaptiveBSF(32, adaptive_sizes(16), k=8, alpha=0.5)
    z = m.encode(torch.randn(40, 32) * 3)
    assert int((z != 0).sum(1).max()) <= 8
    assert int((z != 0).sum(1).min()) == 8  # size-1 blocks can always fill the budget here
    for U in m.units():
        assert torch.allclose(U @ U.T, torch.eye(len(U)), atol=1e-5)
    x_hat = m(torch.randn(4, 32))[0]
    x_hat.sum().backward()


def test_shapes_are_unit_power_and_centred():
    g = torch.Generator().manual_seed(1)
    for name, dim in SHAPES.items():
        x = sample_shape(name, 40000, g)
        assert x.shape[1] == dim
        assert abs((x ** 2).sum(1).mean().item() - 1.0) < 0.02
        assert x.mean(0).abs().max() < 0.02


def test_superposition_and_recovery_bounds():
    S, C, frames = make_data("circle", 0.01, "super", 0, sizes=(200, 20, 20))
    assert len(frames) == 16 and S["train"].shape == (200, 128)
    assert abs((C["train"] ** 2).sum(1).mean().item() - 2.0) < 0.3
    assert abs(recovery([U for U in frames], frames) - 1.0) < 1e-6
    noise = [torch.linalg.qr(torch.randn(128, 2))[0].T for _ in range(4)]
    assert recovery(noise, frames[:1]) < 0.2


def test_fast_frames_match_qr_reconstruction_and_gradient():
    torch.manual_seed(0)
    a = GrassmannianBSF(32, 6, 3, 2).double()
    b = FastGrassmannianBSF(32, 6, 3, 2).double()
    with torch.no_grad():
        a.B_raw.add_(0.3 * torch.randn_like(a.B_raw))
    b.load_state_dict(a.state_dict())
    x = torch.randn(20, 32, dtype=torch.float64)
    for m in (a, b):
        ((m(x)[0] - x) ** 2).mean().backward()
    assert torch.allclose(a(x)[0], b(x)[0], atol=1e-8)
    assert torch.allclose(a.B_raw.grad, b.B_raw.grad, atol=1e-8)
    Q = orthonormal(b.B_raw)
    assert torch.allclose(Q.transpose(1, 2) @ Q, torch.eye(3, dtype=torch.float64).expand(6, 3, 3), atol=1e-8)
