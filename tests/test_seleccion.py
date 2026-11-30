import inspect

import numpy as np
import pytest

from tools import seleccion_electrodos as se


def _A(seed, n=12, m=20):
    return np.random.default_rng(seed).normal(size=(n, m))


def _D(seed, n=12):
    p = np.random.default_rng(seed).uniform(size=(n, 2))
    return np.linalg.norm(p[:, None] - p[None], axis=2)


@pytest.mark.parametrize('nombre', ['aleatorio', 'voronoi', 'dopt', 'hibrido'])
def test_interfaz_comun(nombre):
    A, D = _A(0), _D(0)
    for K in (1, 4, 12):
        idx = se.seleccionar(nombre, A, K, D, seed=3)
        assert idx.shape == (K,)
        assert len(np.unique(idx)) == K
        assert np.all(np.diff(idx) > 0)
        assert idx.min() >= 0 and idx.max() < A.shape[0]


@pytest.mark.parametrize('nombre', ['aleatorio', 'voronoi', 'dopt', 'hibrido'])
def test_K_fuera_de_rango(nombre):
    with pytest.raises(ValueError):
        se.seleccionar(nombre, _A(0), 0, _D(0), seed=0)
    with pytest.raises(ValueError):
        se.seleccionar(nombre, _A(0), 13, _D(0), seed=0)


def test_firmas_no_reciben_datos_ni_grupos():
    prohibidos = {'y', 'x', 'grupo', 'grupos', 'datos', 'torso', 'cage', 'run'}
    for f in se.SELECTORES.values():
        assert not prohibidos & set(inspect.signature(f).parameters)


def test_aleatorio_reproducible_y_distinto_por_semilla():
    A = _A(0)
    assert np.array_equal(se.aleatorio(A, 5, seed=7), se.aleatorio(A, 5, seed=7))
    assert not np.array_equal(se.aleatorio(A, 5, seed=7), se.aleatorio(A, 5, seed=8))


def test_voronoi_radio_de_cobertura_no_crece_con_K():
    D = _D(1, n=30)
    radios = []
    for K in range(1, 11):
        c = se.voronoi(None, K, D)
        radios.append(D[:, c].min(axis=1).max())
    assert all(b <= a + 1e-12 for a, b in zip(radios, radios[1:]))


def test_dopt_coincide_con_referencia_por_fuerza_bruta():
    A = _A(2, n=10, m=14)
    for K in (1, 3, 6):
        assert np.array_equal(se.dopt_greedy(A, K, lambda0=0.5), se.dopt_greedy_referencia(A, K, lambda0=0.5))


def test_dopt_ganancias_no_crecientes_y_logdet_monotono():
    A = _A(3, n=15, m=10)
    lam0 = 0.3
    orden, gains = se.dopt_greedy_detalle(A, 8, lambda0=lam0)
    M = lam0 * np.eye(10)
    for i, g in zip(orden, gains):
        assert np.isclose(se._ganancias_dopt(M, A[[i]])[0], g)
        M = M + np.outer(A[i], A[i])
    assert all(g >= 0 for g in gains)
    assert all(b <= a + 1e-9 for a, b in zip(gains, gains[1:]))


def test_dopt_estable_con_columnas_mal_escaladas():
    rng = np.random.default_rng(4)
    A = rng.normal(size=(12, 20)) * np.logspace(-4, 4, 20)[None, :]
    lam0 = 1e-2
    ref = se.dopt_greedy_referencia(A, 5, lambda0=lam0)
    assert np.array_equal(se.dopt_greedy(A, 5, lambda0=lam0), ref)


def test_hibrido_un_electrodo_por_celda_y_cobertura():
    A, D = _A(5, n=20, m=12), _D(5, n=20)
    K = 5
    idx = se.hibrido(A, K, D, lambda0=0.1)
    centros = se._centros_farthest_point(D, K)
    dueno = np.argmin(D[:, centros], axis=1)
    celdas = [set(np.where(dueno == t)[0]) for t in range(K)]
    assert len(idx) == K
    assert all(sum(i in c for i in idx) == 1 for c in celdas)
    assert all(len(c) > 0 for c in celdas)


def test_hibrido_determinista():
    A, D = _A(6, n=20, m=12), _D(6, n=20)
    assert np.array_equal(se.hibrido(A, 6, D, lambda0=0.1), se.hibrido(A, 6, D, lambda0=0.1))


def test_lambda0_no_positivo_falla():
    with pytest.raises(ValueError):
        se.dopt_greedy(_A(0), 3, lambda0=0.0)
    with pytest.raises(ValueError):
        se.hibrido(_A(0), 3, _D(0), lambda0=-1.0)


def test_distancias_geodesicas_en_tetraedro():
    v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1.]])
    f = np.array([[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]])
    D = se.distancias_geodesicas(v, f, [0, 1, 2, 3])
    assert D.shape == (4, 4)
    assert np.allclose(np.diag(D), 0)
    assert np.isclose(D[0, 1], 1.0)
    assert np.isclose(D[1, 2], np.sqrt(2))


def test_dopt_telescopia():
    A = np.random.default_rng(123).normal(size=(10, 6))
    lam0 = 0.7
    orden, ganancias = se.dopt_greedy_detalle(A, 5, lambda0=lam0)
    valor = np.linalg.slogdet(lam0 * np.eye(6) + A[orden].T @ A[orden])[1] - 6 * np.log(lam0)
    np.testing.assert_allclose(sum(ganancias), valor, rtol=1e-8)


def test_dopt_cota_nemhauser():
    from itertools import combinations
    A = np.random.default_rng(321).normal(size=(10, 6))
    lam0 = 0.5
    def valor(indices):
        filas = A[list(indices)]
        return np.linalg.slogdet(lam0 * np.eye(6) + filas.T @ filas)[1] - 6 * np.log(lam0)
    optimo = max(valor(c) for c in combinations(range(10), 3))
    assert valor(se.dopt_greedy(A, 3, lambda0=lam0)) >= (1 - 1 / np.e) * optimo
