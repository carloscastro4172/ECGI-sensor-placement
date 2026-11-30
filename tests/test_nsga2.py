import numpy as np

from tools import correr_nsga2 as N
from tools.utah2002_tikhonov import metricas, reconstruir


def test_re_por_estadisticos_igual_a_reconstruccion_directa():
    rng = np.random.default_rng(0)
    A = rng.normal(size=(30, 50))
    X = rng.normal(size=(50, 400))
    Y = A @ X + 0.1 * rng.normal(size=(30, 400))
    S = np.array([0, 3, 7, 11, 20, 29])
    malla = np.array([1e-3, 1.0, 10.0])
    re = N.re_lambdas(A, S, [N.estadisticos(Y, X)], malla)[0]
    esperado = [metricas(reconstruir(A[S], Y[S], lam), X)['re'] for lam in malla]
    assert np.allclose(re, esperado)
    assert np.allclose(N.re_lambdas(A, np.array([], int), [N.estadisticos(Y, X)], malla), 1)


def test_ponderado_igual_a_reconstruccion_directa():
    from tools.correr_tikhonov_ponderado import ponderar
    rng = np.random.default_rng(1)
    A = rng.normal(size=(30, 50))
    X = rng.normal(size=(50, 300))
    Y = A @ X + 0.1 * rng.normal(size=(30, 300))
    S = np.array([1, 4, 9, 15, 22])
    w = rng.uniform(0.5, 2, size=len(S))
    r = np.sqrt(w)
    Aw = A[S] * r[:, None]
    re = N.re_lambdas(Aw, np.arange(len(S)), ponderar([N.estadisticos(Y, X)], S, w), np.array([0.5]))[0, 0]
    assert np.isclose(re, metricas(reconstruir(Aw, Y[S] * r[:, None], 0.5), X)['re'])


def test_historia_guarda_una_poblacion_por_generacion():
    rng = np.random.default_rng(0)
    A = rng.normal(size=(192, 40))
    p = rng.uniform(size=(192, 3))
    geo = {'A': A, 'D': np.linalg.norm(p[:, None] - p[None], axis=2), 'lambda0': 1.0}
    X = rng.normal(size=(40, 50))
    st = [N.estadisticos(A @ X + rng.normal(size=(192, 50)), X)]
    antes, N.GENERACIONES = N.GENERACIONES, 3
    try:
        hist = []
        N.nsga2(geo, st, rng, historia=hist)
    finally:
        N.GENERACIONES = antes
    assert np.array(hist).shape == (3, N.POBLACION, 2)
