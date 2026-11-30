import inspect

import numpy as np
import pytest

from tools import etapa2_probabilistico as p
from tools.utah2002_tikhonov import reconstruir, reconstruir_normal


def test_posterior_equivale_a_tikhonov():
    rng = np.random.default_rng(4)
    a = rng.normal(size=(5, 9))
    y = rng.normal(size=(5, 3))
    tau2, sigma2 = 2.0, 0.3
    mu, var = p.posterior_gaussiano(a, y, np.zeros(9), tau2 * np.eye(9), sigma2)
    np.testing.assert_allclose(mu, reconstruir(a, y, sigma2 / tau2), atol=1e-12)
    np.testing.assert_allclose(mu, reconstruir_normal(a, y, sigma2 / tau2), atol=1e-12)
    assert np.all(var > 0)


def test_cobertura_y_pit_gaussiano():
    x = np.random.default_rng(3).normal(size=(10, 20000))
    m = p.metricas_probabilisticas(np.zeros_like(x), np.ones_like(x), x)
    for nivel in (50, 90, 95):
        assert abs(m['cobertura'][str(nivel)] - nivel / 100) < 0.005
    assert m['pit_ks'] < 0.005


def test_normalizacion_solo_entrenamiento():
    rng = np.random.default_rng(0)
    datos = {g: (rng.normal(size=(3, 6)), rng.normal(size=(4, 6))) for g in ('a', 'b', 'prueba')}
    a = p.normalizacion(datos, ['a', 'b'])
    datos['prueba'] = tuple(v + 1000 for v in datos['prueba'])
    b = p.normalizacion(datos, ['a', 'b'])
    for clave in a:
        np.testing.assert_array_equal(a[clave], b[clave])


def test_mascaras_independientes_de_grupos():
    assert list(inspect.signature(p.mascaras).parameters) == ['n', 'rng', 'electrodos']
    a = p.mascaras(30, np.random.default_rng(5), 192)
    b = p.mascaras(30, np.random.default_rng(5), 192)
    np.testing.assert_array_equal(a, b)
    assert set(a.sum(axis=1)) <= {16, 32, 64, 96, 192}


def test_ensemble():
    mu, al, ep = p.ensemble(np.array([[1., 3.], [3., 5.]]), np.log(np.array([[2., 4.], [4., 6.]])))
    np.testing.assert_allclose(mu, [2, 4])
    np.testing.assert_allclose(al, [3, 5])
    np.testing.assert_allclose(ep, [1, 1])


def test_red_mascara_permutacion_y_estabilidad():
    torch = pytest.importorskip('torch')
    red = p.modelo()
    y = torch.randn(2, 192, requires_grad=True)
    m = torch.zeros(2, 192); m[:, :32] = 1
    pos = torch.randn(192, 3)
    mu, logvar = red(y, m, pos)
    mu.sum().backward()
    assert torch.count_nonzero(y.grad[:, 32:]) == 0
    perm = torch.randperm(192)
    mu2, l2 = red(y[:, perm], m[:, perm], pos[perm])
    torch.testing.assert_close(mu, mu2, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(logvar, l2, atol=1e-6, rtol=1e-5)
    assert sum(v.numel() for v in red.parameters()) < 1_000_000
    assert torch.isfinite(p.perdida(torch.full_like(mu, 1e5), mu, logvar))


def test_perdida_gaussiana_manual():
    torch = pytest.importorskip('torch')
    x = torch.tensor([1., 3.]); mu = torch.tensor([0., 1.]); lv = torch.log(torch.tensor([1., 4.]))
    assert p.perdida(x, mu, lv).item() == pytest.approx((0.5 + (np.log(4) + 1) / 2) / 2)


def test_transformacion_del_sistema_normalizado():
    from tools.correr_etapa2_piloto import sistema_normalizado
    rng = np.random.default_rng(1)
    a = rng.normal(size=(3, 4)); x = rng.normal(size=(4, 8))
    norm = {'x_media': rng.normal(size=4), 'x_desviacion': rng.uniform(.2, 2, 4),
            'y_media': rng.normal(size=3), 'y_desviacion': rng.uniform(.2, 2, 3)}
    an, desplazamiento = sistema_normalizado(a, norm)
    xn = (x - norm['x_media'][:, None]) / norm['x_desviacion'][:, None]
    yn = (a @ x - norm['y_media'][:, None]) / norm['y_desviacion'][:, None]
    np.testing.assert_allclose(an @ xn + desplazamiento[:, None], yn, atol=1e-12)
