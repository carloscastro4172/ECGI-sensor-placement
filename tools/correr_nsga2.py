"""Piloto NSGA-II: genoma binario de 192 electrodos, minimiza (RE, K). Ejecutar con UTAH2002_DIR definido.

A diferencia de los selectores de seleccion_electrodos, este SÍ usa señales: el RE de aptitud
se calcula solo con los grupos de entrenamiento externos del pliegue; el grupo de prueba
solo se usa para evaluar el frente final. λ de Tikhonov se elige por individuo con los mismos
grupos de entrenamiento (como elegir_lambda_grupos).

RE exacto sin reconstruir: con A_S = U diag(s) Vᵀ y f = s/(s²+λ),
  ||x̂ - X||² = Σ f² uᵢᵀ G_SS uᵢ - 2 Σ f uᵢᵀ C_S vᵢ + ||X||²,  G = Y Yᵀ, C = Y Xᵀ,
así que cada evaluación cuesta lo mismo sin importar el número de frames.
"""
import json
import os
import time
from pathlib import Path

import numpy as np
from scipy.linalg import svd

from . import utah2002_protocolo as P

BASE = Path(__file__).resolve().parents[1]
DESTINO = BASE / 'docs/resultados'
POBLACION, GENERACIONES, SEMILLA = 100, 300, 0
KS_REF = (16, 32, 64, 96)


def estadisticos(Y, X):
    return Y @ Y.T, Y @ X.T, float(np.sum(X * X))


def re_lambdas(A, S, stats, malla):
    """RE (len(stats) x len(malla)) del Tikhonov con electrodos S, para cada grupo y cada λ."""
    if len(S) == 0:
        return np.ones((len(stats), len(malla)))  # x̂ = 0
    u, s, vt = svd(A[S], full_matrices=False)
    f = s[None] / (s[None] ** 2 + malla[:, None])  # (λ, r)
    salida = []
    for G, C, xx in stats:
        a = np.einsum('ir,ij,jr->r', u, G[np.ix_(S, S)], u)
        b = np.einsum('ir,ij,rj->r', u, C[S], vt)
        e2 = (f ** 2) @ a - 2 * f @ b + xx
        salida.append(np.sqrt(np.maximum(e2, 0) / xx))
    return np.array(salida)


def aptitud(A, S, stats_ent, malla):
    """(RE medio de entrenamiento con el mejor λ, λ)."""
    re = re_lambdas(A, S, stats_ent, malla).mean(axis=0)
    j = int(np.argmin(re))
    return float(re[j]), float(malla[j])


def poblacion_inicial(geo, rng, n=POBLACION):
    """Semillas heurísticas (voronoi, dopt, híbrido para cada K de referencia) + densidades variadas.

    Con densidad fija 0.5 la población arranca toda en K≈96 y el frente cubre mal los K pequeños.
    """
    X0 = []
    for metodo in ('voronoi', 'dopt', 'hibrido'):
        for k in KS_REF:
            fila = np.zeros(192, bool)
            fila[P.seleccion(geo, metodo, k, 0)[0]] = True
            X0.append(fila)
    while len(X0) < n:
        X0.append(rng.uniform(size=192) < rng.uniform(0.03, 0.6))
    return np.array(X0)


def nsga2(geo, stats_ent, rng, objetivos=None, n_obj=2, semilla=SEMILLA, historia=None):
    """objetivos(S) -> lista de n_obj valores a minimizar; por defecto (RE entrenamiento, K).

    historia: lista opcional; recibe la matriz F (población x n_obj) de cada generación.
    """
    from pymoo.algorithms.moo.nsga2 import NSGA2
    from pymoo.core.problem import Problem
    from pymoo.operators.crossover.pntx import TwoPointCrossover
    from pymoo.operators.mutation.bitflip import BitflipMutation
    from pymoo.optimize import minimize

    A = geo['A']
    if objetivos is None:
        objetivos = lambda S: [aptitud(A, S, stats_ent, P.LAMBDAS)[0], len(S)]  # noqa: E731

    class Seleccion(Problem):
        def __init__(self):
            super().__init__(n_var=192, n_obj=n_obj, xl=0, xu=1, vtype=bool)

        def _evaluate(self, X, out, *args, **kwargs):
            out['F'] = np.array([objetivos(np.flatnonzero(x)) for x in X])

    algoritmo = NSGA2(pop_size=POBLACION, sampling=poblacion_inicial(geo, rng),
                      crossover=TwoPointCrossover(), mutation=BitflipMutation(), eliminate_duplicates=True)
    callback = None if historia is None else (lambda alg: historia.append(alg.pop.get('F').copy()))
    return minimize(Seleccion(), algoritmo, ('n_gen', GENERACIONES), seed=semilla, verbose=False,
                    callback=callback).X


def evaluar(A, S, stats_ent, stats_prueba):
    re_ent, lam = aptitud(A, S, stats_ent, P.LAMBDAS)
    re_prueba = float(re_lambdas(A, S, [stats_prueba], np.array([lam]))[0, 0])
    return {'K': len(S), 're_entrenamiento': re_ent, 're_prueba': re_prueba, 'lambda': lam, 'indices': S.tolist()}


def main():
    from .correr_piloto2 import cargar_runs
    from .utah2002_particiones import cargar_manifiesto, pliegues

    inicio = time.perf_counter()
    root = os.environ['UTAH2002_DIR']
    grupos = cargar_manifiesto(BASE / 'tools/utah2002_manifest.json')['grupos']
    geo = P.geometria_electrodos(root)
    _, datos = cargar_runs(root, grupos)
    stats = {g: estadisticos(*datos[g]) for g in datos}
    rng = np.random.default_rng(SEMILLA)
    resultado = {'poblacion': POBLACION, 'generaciones': GENERACIONES, 'semilla': SEMILLA, 'pliegues': {}}
    for prueba, info in pliegues(grupos).items():
        t0 = time.perf_counter()
        ent = [stats[g] for g in info['entrenamiento']]
        frente = sorted((evaluar(geo['A'], np.flatnonzero(x), ent, stats[prueba]) for x in nsga2(geo, ent, rng)),
                        key=lambda r: r['K'])
        ref = {f'{m}_{k}': evaluar(geo['A'], P.seleccion(geo, m, k, 0)[0], ent, stats[prueba])
               for m in ('hibrido', 'voronoi') for k in (*KS_REF, 192)}
        resultado['pliegues'][prueba] = {'frente': frente, 'referencias': ref, 'segundos': time.perf_counter() - t0}
        print(f'\n== prueba {prueba} ({time.perf_counter() - t0:.0f} s)')
        for k in KS_REF:
            mejor = min((r for r in frente if r['K'] <= k), key=lambda r: r['re_entrenamiento'], default=None)
            h = ref[f'hibrido_{k}']
            print(f'K<={k:3d}  nsga2 K={mejor["K"] if mejor else "-":>3} RE ent {mejor["re_entrenamiento"] if mejor else float("nan"):.3f}'
                  f' prueba {mejor["re_prueba"] if mejor else float("nan"):.3f}   |  hibrido RE ent {h["re_entrenamiento"]:.3f} prueba {h["re_prueba"]:.3f}')
        print(f'completo (192) RE prueba {ref["hibrido_192"]["re_prueba"]:.3f}', flush=True)
    resultado['duracion_total_segundos'] = time.perf_counter() - inicio
    (DESTINO / 'nsga2_piloto.json').write_text(json.dumps(resultado, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
