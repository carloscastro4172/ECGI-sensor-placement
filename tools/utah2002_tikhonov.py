"""Reconstrucción Tikhonov y selección en una partición de validación."""
import numpy as np
from scipy.linalg import svd

from .utah2002_forward import correlacion_espacial


def _factor(A):
    return svd(A, full_matrices=False, check_finite=True)


def _reconstruir(factor, y, lam, proyeccion=None):
    if not np.isfinite(lam) or lam <= 0:
        raise ValueError('lambda debe ser positivo y finito')
    u, s, vt = factor
    if proyeccion is None:
        proyeccion = u.T @ y
    return vt.T @ ((s / (s * s + lam))[:, None] * proyeccion)


def reconstruir(A, y, lam):
    if not np.isfinite(lam) or lam <= 0:
        raise ValueError('lambda debe ser positivo y finito')
    return _reconstruir(_factor(A), np.asarray(y), lam)


def elegir_lambda(A, y_train, y_val, x_val, candidatos):
    A, y_train, y_val, x_val = map(np.asarray, (A, y_train, y_val, x_val))
    if y_train.ndim != 2 or y_train.shape[0] != A.shape[0] or y_train.shape[1] == 0:
        raise ValueError('y_train debe tener forma compatible con A')
    if y_val.ndim != 2 or x_val.ndim != 2 or y_val.shape != (A.shape[0], x_val.shape[1]) or x_val.shape[0] != A.shape[1] or not x_val.shape[1]:
        raise ValueError('partición de validación incompatible')
    candidatos = list(candidatos)
    if not candidatos or any(not np.isfinite(lam) or lam <= 0 for lam in candidatos):
        raise ValueError('los candidatos lambda deben ser positivos y finitos')
    factor = _factor(A)
    return min(candidatos, key=lambda lam: np.linalg.norm(_reconstruir(factor, y_val, lam) - x_val))


def metricas(x_hat, x_true):
    x_hat, x_true = np.asarray(x_hat), np.asarray(x_true)
    error = x_hat - x_true
    return {'rmse': float(np.sqrt(np.mean(error ** 2))),
            'cc': correlacion_espacial(x_hat, x_true),
            're': float(np.linalg.norm(error) / np.linalg.norm(x_true))}


def reconstruir_normal(A, y, lam):
    """Referencia: ecuaciones normales (A^T A + lam I) x = A^T y. Solo para verificar la SVD."""
    if not np.isfinite(lam) or lam <= 0:
        raise ValueError('lambda debe ser positivo y finito')
    A, y = np.asarray(A, float), np.asarray(y, float)
    M = A.T @ A + lam * np.eye(A.shape[1])
    return np.linalg.solve(M, A.T @ y)
