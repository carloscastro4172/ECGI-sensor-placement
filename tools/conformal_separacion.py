"""Calibración con priors ajustados exclusivamente sobre runs de calibración."""
import numpy as np
from . import conformal as C, etapa2_probabilistico as P
from .correr_etapa2_piloto import parametros_prior, sistema_normalizado
from .correr_conformal_piloto import prediccion

GRUPOS = ('Control', 'I2', 'I3')


def verificar_particion(runs, seleccion, calibracion, externo):
    grupos = set(('Control', 'I1', 'I2', 'I3')) - {externo}
    assert externo in ('Control', 'I1', 'I2', 'I3')
    assert set(runs) == set(seleccion) == set(calibracion) == grupos
    assert all(seleccion[g] and calibracion[g] for g in grupos), 'grupo sin runs de selección o calibración'
    assert all(not set(seleccion[g]) & set(calibracion[g]) and set(seleccion[g]) | set(calibracion[g]) == {n for n, _ in runs[g]} for g in grupos)
    assert not {(externo, n) for n, _ in runs.get(externo, [])} & {(g, n) for parte in (seleccion, calibracion) for g in parte for n in parte[g]}


def subconjunto(runs, indices, externo='I1'):
    grupos = tuple(g for g in ('Control', 'I1', 'I2', 'I3') if g != externo)
    assert set(runs) == set(indices) == set(grupos)
    salida = {}
    for g in grupos:
        pares = [(n, r) for n, r in runs[g] if n in indices[g]]
        assert {n for n, _ in pares} == set(indices[g]) and pares
        salida[g] = tuple(np.concatenate([r[k] for _, r in pares], axis=1) for k in ('torso', 'cage'))
    return salida


def predicciones_calibracion(runs, seleccion, calibracion, matriz, electrodos, delta, sigma2, externo='I1'):
    grupos = tuple(g for g in ('Control', 'I1', 'I2', 'I3') if g != externo)
    verificar_particion(runs, seleccion, calibracion, externo)
    datos = subconjunto(runs, calibracion, externo)
    salida = {g: [] for g in grupos}
    for g in grupos:
        ajuste = tuple(h for h in grupos if h != g)
        ajuste_runs = {(h, n) for h in ajuste for n in calibracion[h]}
        seleccion_runs = {(h, n) for h in grupos for n in seleccion[h]}
        assert not ajuste_runs & seleccion_runs and externo not in ajuste and g not in ajuste
        norm = P.normalizacion(datos, ajuste)
        a, off = sistema_normalizado(matriz, norm)
        prior = parametros_prior(datos, ajuste, norm, delta)
        for n, run in runs[g]:
            if n in calibracion[g]:
                for metodo, idx in electrodos.items():
                    mu, sd = prediccion(run, idx, norm, a, off, prior, sigma2)
                    salida[g].append((n, metodo, mu, sd))
    return salida


def scores_calibracion(runs, seleccion, calibracion, matriz, electrodos, delta, sigma2, externo='I1'):
    pred = predicciones_calibracion(runs, seleccion, calibracion, matriz, electrodos, delta, sigma2, externo)
    return {g: [np.abs(dict(runs[g])[n]['cage'] - mu) / sd for n, _, mu, sd in pred[g]] for g in pred}
