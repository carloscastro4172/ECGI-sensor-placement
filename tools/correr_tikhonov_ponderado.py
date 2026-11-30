"""Tikhonov ponderado por densidad de electrodos: min ||W^½(A_S x - y_S)||² + λ||x||².

Hipótesis a probar: la ventaja de NSGA-II viene de corregir que Tikhonov pesa igual cada fila,
sobrerrepresentando las zonas con electrodos densos. Pesos sin datos, solo geometría, fijados a priori:
  - 'area': área de la celda de Voronoi geodésica de cada electrodo sobre tank_771_closed
            (cada vértice va al electrodo más cercano y aporta 1/3 del área de sus triángulos).
  - 'knn':  (distancia geodésica media a los 4 vecinos)² — proxy local, sin las tapas de la malla.
Los pesos se recalculan con solo los electrodos de S y se normalizan a media 1. λ por pliegue
con los grupos de entrenamiento, como siempre. Ejecutar con UTAH2002_DIR.
"""
import json
import os
from pathlib import Path

import numpy as np
import scipy.io as sio
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

from . import utah2002_protocolo as P
from .correr_nsga2 import BASE, DESTINO, KS_REF, aptitud, estadisticos, re_lambdas


def malla_torso(root):
    tank = sio.loadmat(Path(root) / 'Meshes/tank_771_closed.mat', squeeze_me=True, struct_as_record=False)['torso']
    return np.asarray(tank.node, float).T, np.asarray(tank.face, int).T - 1


def distancias_a_vertices(V, F, idx):
    aristas = np.unique(np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1), axis=0)
    peso = np.linalg.norm(V[aristas[:, 0]] - V[aristas[:, 1]], axis=1)
    G = coo_matrix((np.r_[peso, peso], (np.r_[aristas[:, 0], aristas[:, 1]], np.r_[aristas[:, 1], aristas[:, 0]])),
                   shape=(len(V),) * 2).tocsr()
    return dijkstra(G, directed=False, indices=idx)  # (len(idx), n_vertices)


def area_vertices(V, F):
    a = 0.5 * np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1)
    return np.bincount(F.ravel(), weights=np.repeat(a / 3, 3), minlength=len(V))


def pesos(tipo, S, Dv, av, D):
    if tipo == 'area':
        w = np.bincount(np.argmin(Dv[S], axis=0), weights=av, minlength=len(S))
    else:
        sub = D[np.ix_(S, S)]
        k = min(4, len(S) - 1)
        w = np.sort(sub, axis=1)[:, 1:k + 1].mean(axis=1) ** 2
    return w / w.mean()


def ponderar(stats, S, w):
    """Estadísticos con filas escaladas por √w, reindexados a S (para usar con A_w = √w A_S)."""
    r = np.sqrt(w)
    return [(G[np.ix_(S, S)] * np.outer(r, r), C[S] * r[:, None], xx) for G, C, xx in stats]


def main():
    from .correr_piloto2 import cargar_runs
    from .utah2002_particiones import cargar_manifiesto, pliegues

    root = os.environ['UTAH2002_DIR']
    grupos = cargar_manifiesto(BASE / 'tools/utah2002_manifest.json')['grupos']
    geo = P.geometria_electrodos(root)
    A, D = geo['A'], geo['D']
    V, F = malla_torso(root)
    Dv, av = distancias_a_vertices(V, F, geo['idx']), area_vertices(V, F)
    _, datos = cargar_runs(root, grupos)
    stats = {g: estadisticos(*datos[g]) for g in datos}

    def re_prueba(S, ent, prueba, tipo=None):
        if tipo is None:
            Aw, ent_w, pru_w, T = A, ent, [stats[prueba]], S
        else:
            w = pesos(tipo, S, Dv, av, D)
            Aw, ent_w, pru_w, T = A[S] * np.sqrt(w)[:, None], ponderar(ent, S, w), ponderar([stats[prueba]], S, w), np.arange(len(S))
        _, lam = aptitud(Aw, T, ent_w, P.LAMBDAS)
        return float(re_lambdas(Aw, T, pru_w, np.array([lam]))[0, 0])

    w192 = {t: pesos(t, np.arange(192), Dv, av, D) for t in ('area', 'knn')}
    print('pesos 192 (min/mediana/max):', {t: np.round(np.percentile(w, [0, 50, 100]), 2).tolist() for t, w in w192.items()})
    salida = {'pliegues': {}}
    for prueba, info in pliegues(grupos).items():
        ent = [stats[g] for g in info['entrenamiento']]
        r = {}
        for k in (*KS_REF, 192):
            S = np.arange(192) if k == 192 else P.seleccion(geo, 'hibrido', k, 0)[0]
            for tipo in (None, 'area', 'knn'):
                r[f'{tipo or "plano"}_{k}'] = re_prueba(S, ent, prueba, tipo)
        salida['pliegues'][prueba] = r
        print(prueba, {k: round(v, 3) for k, v in r.items() if k.endswith('_192')}, flush=True)
    print(f'\nhibrido, RE prueba medio{"":4s}' + ''.join(f'{k:>8d}' for k in (*KS_REF, 192)))
    for tipo in ('plano', 'area', 'knn'):
        print(f'{tipo:28s}' + ''.join(f'{np.mean([p[f"{tipo}_{k}"] for p in salida["pliegues"].values()]):8.3f}'
                                     for k in (*KS_REF, 192)))
    (DESTINO / 'tikhonov_ponderado.json').write_text(json.dumps(salida, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
