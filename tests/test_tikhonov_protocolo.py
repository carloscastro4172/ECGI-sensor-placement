import numpy as np
import pytest

from tools.utah2002_tikhonov import reconstruir, reconstruir_normal


def test_svd_igual_a_ecuaciones_normales():
    rng = np.random.default_rng(10)
    A = rng.normal(size=(192, 599))
    y = rng.normal(size=(192, 37))
    for lam in (1e-4, 1e-2, 1.0):
        x_svd = reconstruir(A, y, lam)
        x_ne = reconstruir_normal(A, y, lam)
        assert x_svd.shape == (599, 37)
        # error relativo de norma; las ecuaciones normales pierden ~cond(A^TA+lam)*eps
        cond = np.linalg.cond(A.T @ A + lam * np.eye(599))
        assert np.linalg.norm(x_svd - x_ne) / np.linalg.norm(x_ne) <= max(1e-12, 1e-16 * cond * 10)


def test_ecuaciones_normales_residuo_cero():
    rng = np.random.default_rng(11)
    A = rng.normal(size=(40, 120))
    y = rng.normal(size=(40, 3))
    lam = 0.05
    x = reconstruir_normal(A, y, lam)
    residuo = (A.T @ A + lam * np.eye(120)) @ x - A.T @ y
    assert np.linalg.norm(residuo) <= 1e-10 * np.linalg.norm(A.T @ y)


def test_ajuste_de_datos_con_lambda_pequena_en_matriz_de_filas_completas():
    # A es 192x599 (filas independientes): con lambda muy pequeña el ajuste de y es casi exacto.
    # No se exige recuperar un x verdadero: el sistema es subdeterminado.
    rng = np.random.default_rng(12)
    A = rng.normal(size=(192, 599))
    y = rng.normal(size=(192, 2))
    x = reconstruir(A, y, 1e-12)
    assert np.linalg.norm(A @ x - y) <= 1e-6 * np.linalg.norm(y)


def test_lambda_invalida():
    A = np.eye(3)
    with pytest.raises(ValueError):
        reconstruir(A, np.ones(3), 0.0)
    with pytest.raises(ValueError):
        reconstruir_normal(A, np.ones(3), -1.0)
