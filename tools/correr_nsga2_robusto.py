"""NSGA-II con 3 objetivos: (RE intacto, RE con 20 % de electrodos perdidos, K). Ejecutar con UTAH2002_DIR.

- λ se elige con el conjunto intacto y se mantiene al perder electrodos (el fallo ocurre después
  de calibrar), igual que en utah2002_protocolo.
- Objetivo de robustez: RE medio de entrenamiento sobre R_ENT patrones de pérdida aleatoria con
  semillas fijas (números aleatorios comunes: el mismo individuo siempre recibe la misma aptitud).
- Evaluación en prueba con semillas de pérdida distintas (1000..1019) y con la pérdida
  informativa (quitar los de mayor apalancamiento), que el optimizador nunca vio.
"""
import json
import os
import time

import numpy as np

from . import utah2002_protocolo as P
from .correr_nsga2 import BASE, DESTINO, KS_REF, SEMILLA, aptitud, estadisticos, nsga2, re_lambdas

PERDIDA, R_ENT = 0.2, 5
SEMILLAS_PRUEBA = range(1000, 1020)


def re_fijo(A, S, stats, lam):
    return re_lambdas(A, S, stats, np.array([lam]))[:, 0].mean()


def objetivos(A, stats_ent):
    def f(S):
        re, lam = aptitud(A, S, stats_ent, P.LAMBDAS)
        rob = np.mean([re_fijo(A, P._perdida_aleatoria(S, PERDIDA, s), stats_ent, lam) for s in range(R_ENT)])
        return [re, rob, len(S)]
    return f


def evaluar(geo, S, ent, prueba):
    A = geo['A']
    re_ent, lam = aptitud(A, S, ent, P.LAMBDAS)
    return {'K': len(S), 're_entrenamiento': re_ent, 'lambda': lam, 'indices': S.tolist(),
            're_entrenamiento_robusto': float(np.mean([re_fijo(A, P._perdida_aleatoria(S, PERDIDA, s), ent, lam)
                                                       for s in range(R_ENT)])),
            're_prueba': re_fijo(A, S, [prueba], lam),
            're_prueba_perdida_aleatoria': float(np.mean([re_fijo(A, P._perdida_aleatoria(S, PERDIDA, s), [prueba], lam)
                                                          for s in SEMILLAS_PRUEBA])),
            're_prueba_perdida_informativa': re_fijo(A, P._perdida_informativa(A, S, PERDIDA, geo['lambda0']), [prueba], lam)}


def main():
    from .correr_piloto2 import cargar_runs
    from .utah2002_particiones import cargar_manifiesto, pliegues

    inicio = time.perf_counter()
    root = os.environ['UTAH2002_DIR']
    grupos = cargar_manifiesto(BASE / 'tools/utah2002_manifest.json')['grupos']
    geo = P.geometria_electrodos(root)
    _, datos = cargar_runs(root, grupos)
    stats = {g: estadisticos(*datos[g]) for g in datos}
    previo = json.load(open(DESTINO / 'nsga2_piloto.json'))['pliegues']
    rng = np.random.default_rng(SEMILLA)
    resultado = {'perdida': PERDIDA, 'patrones_entrenamiento': R_ENT, 'pliegues': {}}
    for prueba, info in pliegues(grupos).items():
        t0 = time.perf_counter()
        ent = [stats[g] for g in info['entrenamiento']]
        X = nsga2(geo, ent, rng, objetivos=objetivos(geo['A'], ent), n_obj=3)
        frente = sorted((evaluar(geo, np.flatnonzero(x), ent, stats[prueba]) for x in X), key=lambda r: r['K'])
        ref = {f'{m}_{k}': evaluar(geo, np.array(S), ent, stats[prueba])
               for k in KS_REF for m, S in (('hibrido', P.seleccion(geo, 'hibrido', k, 0)[0]),
                                            ('nsga2_2obj', min((f for f in previo[prueba]['frente'] if f['K'] <= k),
                                                               key=lambda f: f['re_entrenamiento'])['indices']))}
        resultado['pliegues'][prueba] = {'frente': frente, 'referencias': ref, 'segundos': time.perf_counter() - t0}
        print(f'== {prueba} ({time.perf_counter() - t0:.0f} s), frente de {len(frente)}', flush=True)
    resultado['duracion_total_segundos'] = time.perf_counter() - inicio
    (DESTINO / 'nsga2_robusto.json').write_text(json.dumps(resultado, indent=2) + '\n', encoding='utf-8')
    resumen(resultado)


def resumen(resultado):
    """Por K: del frente 3-obj, el de menor RE de robustez en entrenamiento con K' <= K."""
    claves = ('re_prueba', 're_prueba_perdida_aleatoria', 're_prueba_perdida_informativa')
    print(f'\nRE prueba medio (intacto / pérdida aleatoria 20 % / pérdida informativa 20 %)')
    for k in KS_REF:
        filas = {'hibrido': [], 'nsga2_2obj': [], 'nsga2_3obj': []}
        for p in resultado['pliegues'].values():
            filas['hibrido'].append(p['referencias'][f'hibrido_{k}'])
            filas['nsga2_2obj'].append(p['referencias'][f'nsga2_2obj_{k}'])
            cand = [f for f in p['frente'] if f['K'] <= k]
            filas['nsga2_3obj'].append(min(cand, key=lambda f: f['re_entrenamiento_robusto']))
        for nombre, rs in filas.items():
            print(f'K<={k:3d} {nombre:11s} K~{np.mean([r["K"] for r in rs]):5.1f} ' +
                  ' / '.join(f'{np.mean([r[c] for r in rs]):.3f}' for c in claves))


if __name__ == '__main__':
    main()
