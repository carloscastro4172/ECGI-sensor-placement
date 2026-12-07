"""Métricas electrofisiológicas según el protocolo fijado."""
import numpy as np
from scipy.signal import find_peaks
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra


def picos_r(torso):
    y = np.asarray(torso, float)
    env = np.sqrt(np.mean((y - np.median(y, axis=1, keepdims=True)) ** 2, axis=0))
    env = np.convolve(env, np.ones(11) / 11, mode='same')
    mad = np.median(np.abs(env - np.median(env)))
    p, _ = find_peaks(env, distance=256, prominence=3 * mad)
    return p[(p >= 50) & (p + 100 < y.shape[1])]


def mapas(latido):
    x = np.asarray(latido, float)
    suave = np.apply_along_axis(lambda z: np.convolve(z, np.ones(5) / 5, mode='same'), 1, x)
    at = (np.argmin(np.diff(suave[:, 30:71], axis=1), axis=1) + 31 - 50) * (1000 / 1024)
    st = x[:, 111:121].mean(axis=1) - x[:, 5:21].mean(axis=1)
    return at, st


def metricas(a, b):
    a, b = np.asarray(a), np.asarray(b)
    aa, bb = a - a.mean(), b - b.mean()
    den = np.linalg.norm(aa) * np.linalg.norm(bb)
    return {'mae': float(np.mean(np.abs(a - b))), 'corr': float(np.dot(aa, bb) / den) if den else None}


def distancias_malla(vertices, caras):
    edges = np.vstack((caras[:, [0, 1]], caras[:, [1, 2]], caras[:, [2, 0]]))
    edges = np.unique(np.sort(edges, axis=1), axis=0)
    w = np.linalg.norm(vertices[edges[:, 0]] - vertices[edges[:, 1]], axis=1)
    grafo = coo_matrix((np.r_[w, w], (np.r_[edges[:, 0], edges[:, 1]], np.r_[edges[:, 1], edges[:, 0]])), shape=(len(vertices), len(vertices))).tocsr()
    return dijkstra(grafo, directed=False)


def localizacion(st, sh, referencia, umbral, vertices, distancias):
    nodos = [np.flatnonzero(np.abs(x - referencia) > umbral) for x in (st, sh)]
    if any(len(x) == 0 for x in nodos):
        return None, [len(x) for x in nodos]
    centros = [int(np.argmin(np.sum((vertices - vertices[n].mean(axis=0)) ** 2, axis=1))) for n in nodos]
    d = float(distancias[centros[0], centros[1]])
    return (d if np.isfinite(d) else None), [len(x) for x in nodos]
