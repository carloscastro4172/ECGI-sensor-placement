import numpy as np
import pytest
from tools.conformal import cuantiles, intervalos, evaluar_intervalo, dividir_runs


def test_cuantil_finito():
    assert cuantiles({'Control': [np.array([1., 2., 3., 4.])]}, [0.5])['50']['q'] == 3
    with pytest.raises(ValueError):
        cuantiles({'Control': [np.arange(4)]}, [0.95])


def test_cobertura_gaussiana_iid():
    rng = np.random.default_rng(0)
    q = cuantiles({'Control': [np.abs(rng.normal(size=50000))]}, [.9])['90']['q']
    assert abs(np.mean(np.abs(rng.normal(size=50000)) <= q) - .9) < .01


def test_interval_score_a_mano():
    r = evaluar_intervalo(np.array([0., -2., 3.]), np.full(3, -1.), np.ones(3), .1)
    assert r['cobertura'] == pytest.approx(1/3)
    assert r['is'] == pytest.approx((2 + 22 + 42)/3)


def test_media_no_cambia():
    mu = np.array([1., 2.]); original = mu.copy()
    l, u = intervalos(mu, np.ones(2), 3.)
    np.testing.assert_array_equal(mu, original)
    np.testing.assert_array_equal((l + u)/2, mu)


def test_cuantil_excluye_i1_y_seleccion():
    c = {'Control': [np.array([1., 2., 3.])]}
    q = cuantiles(c, [.5])
    for ajeno in ({'I1': np.array([1e20])}, {'I1': np.array([-1e20])}):
        assert cuantiles(c, [.5]) == q
        with pytest.raises(AssertionError): cuantiles(c | ajeno, [.5])
    s, c_runs = dividir_runs({'Control': [(3, None), (4, None), (5, None), (6, None)]})
    assert s['Control'] == [4, 6] and c_runs['Control'] == [3, 5]


def test_prior_de_grupos_completos_transmite_cambios_de_seleccion():
    from tools.etapa2_probabilistico import posterior_gaussiano
    def q_por_seleccion(valor_s):
        datos_prior = np.array([0., 1., valor_s])
        media = np.array([datos_prior.mean()])
        cov = np.array([[datos_prior.var(ddof=1) + .1]])
        mu, var = posterior_gaussiano(np.ones((1, 1)), np.zeros((1, 3)), media, cov, .001)
        return cuantiles({'Control': [np.abs(1 - mu) / np.sqrt(var[:, None])]}, [.5])
    assert q_por_seleccion(2.) != q_por_seleccion(200.)
