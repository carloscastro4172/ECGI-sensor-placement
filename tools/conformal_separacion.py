"""Calibración con priors ajustados exclusivamente sobre runs de calibración."""
import numpy as np
from . import conformal as C, etapa2_probabilistico as P
from .correr_etapa2_piloto import parametros_prior, sistema_normalizado
from .correr_conformal_piloto import prediccion

GRUPOS = ('Control', 'I2', 'I3')


def subconjunto(runs, indices):
    assert set(runs) == set(GRUPOS) and 'I1' not in runs
    assert set(indices) == set(GRUPOS) and 'I1' not in indices
    salida = {}
    for g in GRUPOS:
        pares = [(n, r) for n, r in runs[g] if n in indices[g]]
        assert {n for n, _ in pares} == set(indices[g]) and pares
        salida[g] = tuple(np.concatenate([r[k] for _, r in pares], axis=1) for k in ('torso', 'cage'))
    return salida


def predicciones_calibracion(runs, seleccion, calibracion, matriz, electrodos, delta, sigma2):
    datos = subconjunto(runs, calibracion)
    assert set(seleccion) == set(GRUPOS) and 'I1' not in seleccion
    assert all(not set(seleccion[g]) & set(calibracion[g]) for g in GRUPOS)
    salida = {g: [] for g in GRUPOS}
    for g in GRUPOS:
        ajuste = tuple(h for h in GRUPOS if h != g)
        ajuste_runs = {(h, n) for h in ajuste for n in calibracion[h]}
        seleccion_runs = {(h, n) for h in GRUPOS for n in seleccion[h]}
        assert not ajuste_runs & seleccion_runs and 'I1' not in ajuste and g not in ajuste
        norm = P.normalizacion(datos, ajuste)
        a, off = sistema_normalizado(matriz, norm)
        prior = parametros_prior(datos, ajuste, norm, delta)
        for n, run in runs[g]:
            if n in calibracion[g]:
                for metodo, idx in electrodos.items():
                    mu, sd = prediccion(run, idx, norm, a, off, prior, sigma2)
                    salida[g].append((n, metodo, mu, sd))
    return salida


def scores_calibracion(runs, seleccion, calibracion, matriz, electrodos, delta, sigma2):
    pred = predicciones_calibracion(runs, seleccion, calibracion, matriz, electrodos, delta, sigma2)
    return {g: [np.abs(dict(runs[g])[n]['cage'] - mu) / sd for n, _, mu, sd in pred[g]] for g in GRUPOS}
