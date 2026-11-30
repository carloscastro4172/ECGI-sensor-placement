import torch
from tools.etapa2_probabilistico import modelo


def test_invariancia_y_sensibilidad_mascaras():
    torch.manual_seed(0)
    torch.set_num_threads(1)
    red = modelo().eval()
    y = torch.randn(2, 192)
    pos = torch.randn(192, 3)
    m = torch.zeros_like(y); m[:, :32] = 1
    with torch.no_grad():
        mu, lv = red(y, m, pos)
        y2 = y.clone(); y2[:, 32:] += 100
        mu2, lv2 = red(y2, m, pos)
        assert torch.equal(mu, mu2) and torch.equal(lv, lv2)
        pos2 = pos.clone(); pos2[32:] += 100
        assert torch.equal(mu, red(y, m, pos2)[0])
        p = torch.randperm(192)
        assert torch.allclose(mu, red(y[:, p], m[:, p], pos[p])[0], atol=1e-6, rtol=0)
        m2 = torch.zeros_like(m); m2[:, 32:64] = 1
        assert not torch.allclose(mu, red(y, m2, pos)[0], atol=1e-6, rtol=0)
        m3 = m.clone(); m3[:, 32:64] = 1
        assert not torch.allclose(mu, red(y, m3, pos)[0], atol=1e-6, rtol=0)
