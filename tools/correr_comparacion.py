"""Comparación congelada; ejecutar con UTAH2002_DIR definido."""
import copy
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from . import utah2002_protocolo as P
from .correr_piloto2 import cargar_runs
from .utah2002_io import load_geometria
from .utah2002_particiones import cargar_manifiesto, pliegues, verificar_hashes
from .utah2002_tikhonov import _factor

BASE = Path(__file__).resolve().parents[1]
DESTINO = BASE / 'docs/resultados'
KS = (16, 32, 64, 96, 192)
SEMILLAS = tuple(range(20))
CODIGO = ('tools/correr_comparacion.py', 'tools/correr_piloto2.py', 'tools/utah2002_protocolo.py',
          'tools/seleccion_electrodos.py', 'tools/utah2002_particiones.py', 'tools/utah2002_tikhonov.py',
          'tools/utah2002_runs.py', 'tools/utah2002_io.py', 'tools/utah2002_forward.py')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def guardar(path, objeto):
    path.write_text(json.dumps(objeto, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')


def protocolo():
    return {'sensores': 192, 'particiones': 'LOGO externo de 4 grupos e interno sobre entrenamiento externo',
            'grupos': ['Control', 'I1', 'I2', 'I3'], 'K': KS, 'semillas_aleatorio': SEMILLAS,
            'metodos': [*P.METODOS, 'completo'], 'lambda_malla': P.LAMBDAS.tolist(),
            'lambda_regla': 'argmin media RE por grupo de entrenamiento externo',
            'lambda0': 'media de norma cuadrada de filas de A', 'reconstruccion': 'SVD de A_S',
            'metricas': ['rmse', 'cc mediana espacial por instante', 're'],
            'perdida_aleatoria': {'p': [0.1, 0.2], 'semilla': 12345, 'lambda': 'fijo'},
            'perdida_informativa': {'p': [0.1, 0.2], 'criterio': 'apalancamiento ridge en S con lambda0', 'lambda': 'fijo'},
            'manifiesto_sha256': sha(BASE / 'tools/utah2002_manifest.json'),
            'codigo_sha256': {f: sha(BASE / f) for f in CODIGO}}


def agregados(resultados):
    agrupados = {}
    for r in resultados:
        agrupados.setdefault((r['metodo'], r['K']), []).append(r)
    resumen, por_fold = [], {}
    for (metodo, k), rs in agrupados.items():
        folds = sorted({r['prueba'] for r in rs})
        valores = {metrica: {f: float(np.mean([r['principal'][metrica] for r in rs if r['prueba'] == f]))
                              for f in folds} for metrica in ('re', 'cc', 'rmse')}
        por_fold[metodo, k] = valores
        metricas = {}
        for metrica, vs in valores.items():
            a = np.array(list(vs.values()))
            metricas[metrica] = {'media': float(a.mean()), 'desviacion_estandar': float(a.std()),
                                 'minimo': float(a.min()), 'maximo': float(a.max()), 'por_fold': vs}
        resumen.append({'metodo': metodo, 'K': k, 'metricas': metricas})
    pares = []
    for k in KS:
        for a in ('voronoi', 'dopt', 'completo'):
            for b in P.METODOS:
                if a == b:
                    continue
                aa, bb = por_fold[a, 192 if a == 'completo' else k], por_fold[b, k]
                for metrica in ('re', 'cc', 'rmse'):
                    dif = {f: aa[metrica][f] - bb[metrica][f] for f in aa[metrica]}
                    v = np.array(list(dif.values()))
                    pares.append({'K': k, 'metodo_a': a, 'metodo_b': b, 'metrica': metrica,
                                  'por_fold': dif, 'media': float(v.mean()), 'minimo': float(v.min()),
                                  'maximo': float(v.max()), 'folds_a_gana': [f for f, x in dif.items() if x > 0] if metrica == 'cc' else [f for f, x in dif.items() if x < 0]})
    return resumen, pares


def figuras(resumen, selecciones, root):
    destino = DESTINO / 'figuras'
    destino.mkdir(parents=True, exist_ok=True)
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, metrica in zip(axs, ('re', 'cc', 'rmse')):
        baseline = next(r for r in resumen if r['metodo'] == 'completo')['metricas'][metrica]['media']
        for metodo in P.METODOS:
            rs = sorted((r for r in resumen if r['metodo'] == metodo), key=lambda r: r['K'])
            x = [r['K'] for r in rs]
            y = np.array([r['metricas'][metrica]['media'] for r in rs])
            sd = np.array([r['metricas'][metrica]['desviacion_estandar'] for r in rs])
            line, = ax.plot(x, y, marker='o', label=metodo)
            ax.fill_between(x, y - sd, y + sd, color=line.get_color(), alpha=.15)
        ax.axhline(baseline, color='black', linestyle='--', label='completo')
        ax.set(xlabel='K', ylabel=metrica.upper(), xticks=KS)
    axs[0].legend()
    fig.tight_layout()
    fig.savefig(destino / 'rendimiento_vs_K.png', dpi=150)
    plt.close(fig)
    pts = np.asarray(load_geometria(root)['tank_192']['pts'], float).T
    fig = plt.figure(figsize=(10, 9))
    for i, metodo in enumerate(P.METODOS, 1):
        ax = fig.add_subplot(2, 2, i, projection='3d')
        s = selecciones[metodo, 32, 0][0]
        ax.scatter(*pts.T, s=5, color='lightgray')
        ax.scatter(*pts[s].T, s=14, color='tab:red')
        ax.set_title(f'{metodo} — semilla 0')
    fig.tight_layout()
    fig.savefig(destino / 'posiciones_K32.png', dpi=150)
    plt.close(fig)


def main():
    inicio = time.perf_counter()
    root = os.environ['UTAH2002_DIR']
    manifiesto = cargar_manifiesto(BASE / 'tools/utah2002_manifest.json')
    if verificar_hashes(root, manifiesto):
        raise ValueError('el dataset no coincide con el manifiesto')
    DESTINO.mkdir(parents=True, exist_ok=True)
    proto_path = DESTINO / 'comparacion_protocolo.json'
    guardar(proto_path, protocolo())
    geo = P.geometria_electrodos(root)
    runs, datos = cargar_runs(root, manifiesto['grupos'])
    selecciones = {}
    for metodo in P.METODOS:
        for k in KS[:-1]:
            for seed in SEMILLAS if metodo == 'aleatorio' else (0,):
                s, tiempo = P.seleccion(geo, metodo, k, seed)
                selecciones[metodo, k, seed] = (s, tiempo, _factor(geo['A'][s]))
                print('seleccion', metodo, k, seed, flush=True)
    s, t = P.seleccion(geo, 'aleatorio', 192, 0)
    selecciones['completo', 192, 0] = (s, t, _factor(geo['A'][s]))
    resultados = []
    for prueba, info in pliegues(manifiesto['grupos']).items():
        entrenamiento = info['entrenamiento']
        longitudes = [(run, d['torso'].shape[1]) for run, d in runs[prueba]]
        for (metodo, k, seed), (s, t, factor) in selecciones.items():
            t0 = time.perf_counter()
            lam = P.elegir_lambda_grupos(factor, datos, entrenamiento, s, P.LAMBDAS)
            t_lambda = time.perf_counter() - t0
            r = P.evaluar_pliegue(geo, datos, metodo, k, seed, prueba, entrenamiento,
                                  S=s, tiempo_sel=t, factor=factor, lam=lam, runs_prueba=longitudes)
            r['indices'] = s.tolist()
            r['entrenamiento'] = entrenamiento
            r['en_borde_inferior'] = bool(lam == P.LAMBDAS[0])
            r['tiempo_lambda'] = t_lambda
            resultados.append(r)
            print('fold', prueba, metodo, k, seed, 'lambda', lam, 'segundos', round(time.perf_counter()-t0, 2), flush=True)
            if metodo == 'completo':
                for m in P.METODOS:
                    for sd in SEMILLAS if m == 'aleatorio' else (0,):
                        otro = copy.deepcopy(r)
                        otro.update(metodo=m, seed=sd)
                        resultados.append(otro)
    resumen, pares = agregados(resultados)
    figuras(resumen, selecciones, root)
    guardar(DESTINO / 'comparacion_completa.json', {'protocolo_sha256': sha(proto_path),
            'resultados': resultados, 'agregados': resumen, 'diferencias_pareadas': pares,
            'duracion_total_segundos': time.perf_counter() - inicio})
    print('completado', time.perf_counter() - inicio, flush=True)


if __name__ == '__main__':
    main()
