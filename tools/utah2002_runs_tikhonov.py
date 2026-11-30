"""Selección de Tikhonov por intervención y evaluación en otro grupo."""
import numpy as np

from .utah2002_io import load_bem
from .utah2002_runs import listar_runs, load_run
from .utah2002_tikhonov import _factor, _reconstruir, metricas


def evaluar_grupo_prueba(root, grupo_prueba, grupos_validacion, lambdas):
    runs = listar_runs(root)
    grupos_validacion = list(grupos_validacion)
    lambdas = np.asarray(list(lambdas), dtype=float)
    if grupo_prueba not in runs or not grupos_validacion or grupo_prueba in grupos_validacion:
        raise ValueError('grupos de validación y prueba deben ser distintos')
    if len(set(grupos_validacion)) != len(grupos_validacion) or any(g not in runs for g in grupos_validacion):
        raise ValueError('grupos de validación inválidos')
    if lambdas.ndim != 1 or not lambdas.size or not np.all(np.isfinite(lambdas) & (lambdas > 0)):
        raise ValueError('lambdas deben ser positivos y finitos')

    factor = _factor(load_bem(root))
    u, s, vt = factor
    yy, xy = np.zeros_like(s), np.zeros_like(s)
    for grupo in grupos_validacion:
        for run in runs[grupo]:
            data = load_run(root, grupo, run)
            y, x = data['torso'], data['cage']
            if not np.isfinite(y).all() or not np.isfinite(x).all():
                raise ValueError(f'datos no finitos en {grupo} {run}')
            uy, vx = u.T @ y, vt @ x
            yy += np.sum(uy * uy, axis=1)
            xy += np.sum(uy * vx, axis=1)
    filtros = s[None, :] / (s[None, :] ** 2 + lambdas[:, None])
    scores = np.sum(filtros ** 2 * yy - 2 * filtros * xy, axis=1)
    lam = float(lambdas[np.argmin(scores)])
    test = [load_run(root, grupo_prueba, run) for run in runs[grupo_prueba]]
    y = np.concatenate([data['torso'] for data in test], axis=1)
    x = np.concatenate([data['cage'] for data in test], axis=1)
    if not np.isfinite(y).all() or not np.isfinite(x).all():
        raise ValueError(f'datos no finitos en grupo de prueba {grupo_prueba}')
    return {'lam': lam, **metricas(_reconstruir(factor, y, lam), x)}
