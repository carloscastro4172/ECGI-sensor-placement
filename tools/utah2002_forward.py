"""Métricas espaciales para el modelo directo."""
import numpy as np


def correlacion_espacial(x, y):
    x = x - x.mean(axis=0, keepdims=True)
    y = y - y.mean(axis=0, keepdims=True)
    denom = np.linalg.norm(x, axis=0) * np.linalg.norm(y, axis=0)
    valid = denom > 0
    if not valid.any():
        return float('nan')
    return float(np.median(np.sum(x[:, valid] * y[:, valid], axis=0) / denom[valid]))


def validar_directo(ecg, egm, A):
    ecg, egm, A = np.asarray(ecg), np.asarray(egm), np.asarray(A)
    if not all(np.isfinite(v).all() for v in (ecg, egm, A)):
        raise ValueError('las señales y la matriz deben ser finitas')
    y = ecg.T
    pred = A @ egm.T
    alpha = float(np.sum(pred * y) / np.sum(pred * pred))
    norm = np.linalg.norm(y)
    perm = np.random.default_rng(42).permutation(egm.shape[1])
    return {'rel_err': float(np.linalg.norm(y - pred) / norm),
            'rel_err_escalado': float(np.linalg.norm(y - alpha * pred) / norm),
            'alpha': alpha, 'corr_mediana': correlacion_espacial(y, pred),
            'corr_control': correlacion_espacial(y, A @ egm[:, perm].T)}
