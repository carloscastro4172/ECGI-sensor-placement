"""Cuantiles e intervalos empíricos para el piloto."""
import math
import numpy as np

GRUPOS = frozenset(('Control', 'I2', 'I3'))


def dividir_runs(runs, externo="I1"):
    assert externo in ('Control', 'I1', 'I2', 'I3') and set(runs) <= set(('Control', 'I1', 'I2', 'I3')) - {externo}
    seleccion, calibracion = {}, {}
    for grupo, pares in runs.items():
        numeros = sorted(r for r, _ in pares)
        assert len(numeros) == len(set(numeros))
        seleccion[grupo], calibracion[grupo] = numeros[1::2], numeros[0::2]
        assert not set(seleccion[grupo]) & set(calibracion[grupo])
    return seleccion, calibracion


def cuantiles(scores, niveles=(.5, .9, .95), externo="I1"):
    assert externo in ('Control', 'I1', 'I2', 'I3') and set(scores) <= set(('Control', 'I1', 'I2', 'I3')) - {externo}
    valores = np.concatenate([np.asarray(a).ravel() for listas in scores.values() for a in listas])
    if not len(valores) or not np.isfinite(valores).all():
        raise ValueError('scores vacíos o no finitos')
    n = len(valores)
    ordenes = [math.ceil((n + 1) * nivel) for nivel in niveles]
    if any(k < 1 or k > n for k in ordenes):
        raise ValueError('nivel no alcanzable con esta muestra')
    valores.partition([k - 1 for k in ordenes])
    return {str(round(nivel * 100)): {'q': float(valores[k-1]), 'n': n} for nivel, k in zip(niveles, ordenes)}


def intervalos(mu, sigma, q):
    return mu - q * sigma, mu + q * sigma


def evaluar_intervalo(x, inferior, superior, alpha):
    return {'cobertura': float(np.mean((x >= inferior) & (x <= superior))),
            'anchura': float(np.mean(superior - inferior)),
            'is': float(np.mean(superior - inferior + 2/alpha * (np.maximum(inferior-x, 0) + np.maximum(x-superior, 0))))}
