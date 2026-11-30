import numpy as np
import pytest
from tools import utah2002_protocolo as P
from tools.utah2002_tikhonov import _factor, _reconstruir, reconstruir_normal
from tests.test_protocolo import _geo, _datos, GRUPOS


def test_malla_congelada():
    assert len(P.LAMBDAS) == 67
    assert P.LAMBDAS[0] == pytest.approx(1e-10)
    assert P.LAMBDAS[-1] == pytest.approx(10)


def test_lambda_igual_a_ecuaciones_normales():
    geo = _geo(n=8, m=12)
    datos = _datos(geo, frames=5)
    S = np.arange(4)
    malla = np.array([0.01, 0.1, 1.0])
    errores = [np.mean([np.linalg.norm(reconstruir_normal(geo['A'][S], datos[g][0][S], lam) - datos[g][1]) / np.linalg.norm(datos[g][1]) for g in GRUPOS[:3]]) for lam in malla]
    assert P.elegir_lambda_grupos(_factor(geo['A'][S]), datos, GRUPOS[:3], S, malla) == malla[np.argmin(errores)]


def test_proyeccion_precalculada_igual_a_ruta_anterior():
    rng = np.random.default_rng(17)
    A = rng.normal(size=(8, 12))
    y = rng.normal(size=(8, 7))
    factor = _factor(A)
    for lam in P.LAMBDAS:
        np.testing.assert_allclose(_reconstruir(factor, y, lam),
                                   _reconstruir(factor, None, lam, proyeccion=factor[0].T @ y),
                                   rtol=1e-14, atol=1e-14)


def test_20_semillas_reproducibles():
    geo = _geo(n=12)
    uno = [P.seleccion(geo, 'aleatorio', 4, seed)[0] for seed in range(20)]
    dos = [P.seleccion(geo, 'aleatorio', 4, seed)[0] for seed in range(20)]
    assert all(np.array_equal(a, b) for a, b in zip(uno, dos))
    assert len({tuple(x) for x in uno}) > 1


@pytest.mark.parametrize('metodo', P.METODOS)
def test_pliegue_corto(metodo):
    geo = _geo()
    r = P.evaluar_pliegue(geo, _datos(geo, frames=4), metodo, 4, 0, 'I3', GRUPOS[:3], runs_prueba=[(1, 4)])
    assert len(r['principal']['por_run']) == 1
    assert set(r['perdida_informativa']) == {0.1, 0.2}
