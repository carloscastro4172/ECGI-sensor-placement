"""E2 (revisión): pérdida de sensores a cuatro tasas, según docs/plans/revision_experimentos.md.

Usa las mismas funciones que el protocolo original (utah2002_protocolo). λ se elige por selector
y pliegue con los grupos de entrenamiento y se mantiene fijo tras la pérdida.
Salida nueva: docs/resultados/revision/e2_perdidas.json. No modifica resultados previos.

Ejecutar desde la raíz:
  UTAH2002_DIR=Dataset/Utah-2002-05-15 /home/carlos/.venvs/ecgi/bin/python -m tools.revision_e2_perdidas
"""
import json
import os
import time
from pathlib import Path

import numpy as np

from . import utah2002_protocolo as P
from .utah2002_tikhonov import metricas

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / 'docs/resultados/revision/e2_perdidas.json'
GRUPOS = ('Control', 'I1', 'I2', 'I3')
KS = (16, 32, 64)
TASAS = (0.1, 0.2, 0.3, 0.4)
SEMILLAS_PERDIDA = (12345, 20001, 20002, 20003, 20004)
SEMILLAS_ALEATORIO = range(20)
METODOS = ('voronoi', 'dopt', 'hibrido')


def re_de(factor, Y_S, X, lam):
    return metricas(P._reconstruir(factor, Y_S, lam), X)['re']


def main():
    t0 = time.perf_counter()
    root = Path(os.environ['UTAH2002_DIR'])
    geo = P.geometria_electrodos(root)
    A, lambda0 = geo['A'], geo['lambda0']
    datos = P.cargar_datos(root, GRUPOS)
    print('datos cargados', round(time.perf_counter() - t0, 1), 's', flush=True)

    resultados = {}
    for K in KS:
        por_metodo = {}
        for metodo in ('aleatorio',) + METODOS:
            semillas = SEMILLAS_ALEATORIO if metodo == 'aleatorio' else (0,)
            acum = {'intacto': [], 'perdida_aleatoria': {p: [] for p in TASAS},
                    'perdida_informativa': {p: [] for p in TASAS}}
            for prueba in GRUPOS:
                entrenamiento = [g for g in GRUPOS if g != prueba]
                intacto_f, ale_f, inf_f = [], {p: [] for p in TASAS}, {p: [] for p in TASAS}
                for seed in semillas:
                    S, _ = P.seleccion(geo, metodo, K, seed)
                    S = np.asarray(S)
                    factor = P._factor(A[S])
                    lam = P.elegir_lambda_grupos(factor, datos, entrenamiento, S, P.LAMBDAS)
                    Yp, Xp = datos[prueba]
                    intacto_f.append(re_de(factor, Yp[S], Xp, lam))
                    for p in TASAS:
                        r_ale = []
                        for sp in SEMILLAS_PERDIDA:
                            Sr = P._perdida_aleatoria(S, p, seed=sp)
                            r_ale.append(re_de(P._factor(A[Sr]), Yp[Sr], Xp, lam))
                        ale_f[p].append(float(np.mean(r_ale)))
                        Si = P._perdida_informativa(A, S, p, lambda0)
                        inf_f[p].append(re_de(P._factor(A[Si]), Yp[Si], Xp, lam))
                acum['intacto'].append(float(np.mean(intacto_f)))
                for p in TASAS:
                    acum['perdida_aleatoria'][p].append(float(np.mean(ale_f[p])))
                    acum['perdida_informativa'][p].append(float(np.mean(inf_f[p])))
            por_metodo[metodo] = {
                'intacto': acum['intacto'],
                'perdida_aleatoria': {str(p): v for p, v in acum['perdida_aleatoria'].items()},
                'perdida_informativa': {str(p): v for p, v in acum['perdida_informativa'].items()}}
            print(f'K={K} {metodo} listo ({round(time.perf_counter() - t0, 1)} s)', flush=True)
        resultados[str(K)] = por_metodo

    # Decisión H2e (protocolo): híbrido < aleatorio con pérdida informativa, en media y en >= 3 de 4 pliegues
    decision = {}
    for K in KS:
        m = resultados[str(K)]
        decision[str(K)] = {}
        for p in TASAS:
            h = np.array(m['hibrido']['perdida_informativa'][str(p)])
            a = np.array(m['aleatorio']['perdida_informativa'][str(p)])
            decision[str(K)][str(p)] = {
                'media_hibrido': float(h.mean()), 'media_aleatorio': float(a.mean()),
                'pliegues_hibrido_mejor': int((h < a).sum()),
                'sostenida': bool(h.mean() < a.mean() and (h < a).sum() >= 3)}

    salida = {'grupos': list(GRUPOS), 'Ks': list(KS), 'tasas': list(TASAS),
              'semillas_perdida_aleatoria': list(SEMILLAS_PERDIDA),
              'semillas_aleatorio_seleccion': list(SEMILLAS_ALEATORIO),
              'resultados': resultados, 'decision_H2e': decision,
              'tiempo_total_s': round(time.perf_counter() - t0, 1)}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(salida, indent=1, ensure_ascii=False, allow_nan=False))
    for K in KS:
        for p in TASAS:
            d = decision[str(K)][str(p)]
            print(f"K={K} p={p}: híbrido {d['media_hibrido']:.4f} vs aleatorio {d['media_aleatorio']:.4f}; "
                  f"híbrido mejor en {d['pliegues_hibrido_mejor']}/4; sostenida={d['sostenida']}")


if __name__ == '__main__':
    main()
