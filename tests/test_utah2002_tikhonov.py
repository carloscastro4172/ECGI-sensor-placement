import numpy as np
import pytest
from tools.utah2002_tikhonov import reconstruir, elegir_lambda, metricas


def test_reconstruccion_sintetica():
    rng = np.random.default_rng(12)
    a = rng.normal(size=(192, 599))
    x = a.T @ rng.normal(size=(192, 3))
    y = a @ x
    estimate = reconstruir(a, y, 1e-8)
    assert metricas(estimate, x)['re'] < .05
    assert elegir_lambda(a, y[:, :1], y[:, 1:], x[:, 1:], [1e-8, 1.0]) == 1e-8


@pytest.mark.parametrize('lam', [0, -1])
def test_lambda_invalido(lam):
    with pytest.raises(ValueError, match='lambda'):
        reconstruir(np.eye(2), np.ones((2, 1)), lam)


def test_metricas():
    x = np.array([[1., 3.], [2., 1.], [4., 2.]])
    assert metricas(x, x) == pytest.approx({'rmse': 0., 'cc': 1., 're': 0.})


def test_seleccion_usa_validacion():
    a = np.eye(2)
    y = np.array([[2.], [4.]])
    x_val = y / 2
    assert elegir_lambda(a, y * 100, y, x_val, [.01, 1., 10.]) == 1.


from tests.test_utah2002_io import ROOT, DATASET
from tools.utah2002_runs_tikhonov import evaluar_grupo_prueba


@DATASET
@pytest.mark.parametrize('group', ['Control', 'I1', 'I2', 'I3'])
def test_tikhonov_real(group):
    groups = ['Control', 'I1', 'I2', 'I3']
    candidates = np.logspace(-6, 1, 36)
    result = evaluar_grupo_prueba(ROOT, group, [g for g in groups if g != group], candidates)
    assert result['lam'] in candidates
    assert all(np.isfinite(value) for value in result.values())
