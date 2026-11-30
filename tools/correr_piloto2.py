"""Ejecutar con UTAH2002_DIR definido: python -m tools.correr_piloto2."""
import json
import os
from itertools import combinations
from pathlib import Path

import numpy as np

from . import utah2002_protocolo as P
from .utah2002_particiones import cargar_manifiesto, pliegues, verificar_hashes
from .utah2002_runs import RUNS, load_run
from .utah2002_tikhonov import _factor


def cargar_runs(root, grupos):
    runs, datos = {}, {}
    for grupo in grupos:
        runs[grupo] = [(r, load_run(root, grupo, r)) for r in RUNS[grupo]]
        datos[grupo] = tuple(np.concatenate([np.asarray(d[k], float) for _, d in runs[grupo]], axis=1)
                             for k in ('torso', 'cage'))
        if not all(np.isfinite(x).all() for x in datos[grupo]):
            raise ValueError(f'datos no finitos en {grupo}')
    return runs, datos


def correlacion_cruzada(runs):
    maximo = -1.0
    for g1, g2 in combinations(runs, 2):
        for _, d1 in runs[g1]:
            for _, d2 in runs[g2]:
                n = min(d1['torso'].shape[1], d2['torso'].shape[1])
                a, b = d1['torso'][:, :n].ravel(), d2['torso'][:, :n].ravel()
                maximo = max(maximo, float(np.corrcoef(a, b)[0, 1]))
    return maximo


def resumir(resultados):
    grupos = {}
    for r in resultados:
        grupos.setdefault((r['metodo'], r['K']), []).append(r)
    resumen = []
    for (metodo, K), rs in grupos.items():
        metricas = {}
        for clave in ('rmse', 'cc', 're'):
            valores = np.array([r['principal'][clave] for r in rs])
            metricas[clave] = {'media': float(valores.mean()), 'desviacion_estandar': float(valores.std()),
                               'minimo': float(valores.min()), 'maximo': float(valores.max())}
        resumen.append({'metodo': metodo, 'K': K, 'metricas': metricas})
    pares = []
    for K in sorted({k for _, k in grupos}):
        metodos = sorted(m for m, k in grupos if k == K)
        for a, b in combinations(metodos, 2):
            def por_fold(m):
                rs = grupos[m, K]
                return {f: np.mean([r['principal']['re'] for r in rs if r['prueba'] == f])
                        for f in {r['prueba'] for r in rs}}
            aa, bb = por_fold(a), por_fold(b)
            diferencias = {f: float(aa[f] - bb[f]) for f in sorted(aa.keys() & bb.keys())}
            v = np.array(list(diferencias.values()))
            pares.append({'K': K, 'metodo_a': a, 'metodo_b': b, 'por_fold': diferencias,
                          'media': float(v.mean()), 'minimo': float(v.min()), 'maximo': float(v.max()),
                          'folds_a_mejor': int(np.sum(v < 0))})
    return resumen, pares


def main():
    root = os.environ['UTAH2002_DIR']
    base = Path(__file__).resolve().parents[1]
    manifiesto = cargar_manifiesto(base / 'tools/utah2002_manifest.json')
    if verificar_hashes(root, manifiesto):
        raise ValueError('el dataset no coincide con el manifiesto')
    geo = P.geometria_electrodos(root)
    runs, datos = cargar_runs(root, manifiesto['grupos'])
    max_corr = correlacion_cruzada(runs)
    selecciones = {}
    for metodo in P.METODOS:
        for K in (16, 32):
            for seed in ((0, 1, 2) if metodo == 'aleatorio' else (0,)):
                S, tiempo = P.seleccion(geo, metodo, K, seed)
                selecciones[metodo, K, seed] = (S, tiempo, _factor(geo['A'][S]))
    S, tiempo = P.seleccion(geo, 'aleatorio', 192, 0)
    selecciones['completo', 192, 0] = (S, tiempo, _factor(geo['A'][S]))
    configuraciones, trabajos = [], []
    for prueba, info in pliegues(manifiesto['grupos']).items():
        for (metodo, K, seed), (S, tiempo, factor) in selecciones.items():
            configuraciones.append((factor, datos, info['entrenamiento'], S))
            trabajos.append((prueba, info['entrenamiento'], metodo, K, seed, S, tiempo, factor))
    lambdas, malla, borde = P.elegir_malla_global(configuraciones)
    resultados = []
    for trabajo, lam in zip(trabajos, lambdas):
        prueba, entrenamiento, metodo, K, seed, S, tiempo, factor = trabajo
        longitudes = [(r, d['torso'].shape[1]) for r, d in runs[prueba]]
        resultados.append(P.evaluar_pliegue(geo, datos, metodo, K, seed, prueba, entrenamiento,
                                           S=S, tiempo_sel=tiempo, factor=factor, lam=lam,
                                           runs_prueba=longitudes))
    resumen, pares = resumir(resultados)
    salida = {'ampliacion_aplicada': bool(borde), 'malla_lambda': malla.tolist(),
              'combinaciones_borde_inicial': int(borde), 'max_correlacion_cruzada': max_corr,
              'correlacion_cruzada_definicion': 'Pearson torso aplanado, frames iniciales comunes',
              'nota': '4 grupos, sin inferencia estadística', 'resultados': resultados,
              'agregados': resumen, 'diferencias_pareadas': pares}
    destino = base / 'docs/resultados/piloto2_seleccion.json'
    destino.write_text(json.dumps(salida, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
