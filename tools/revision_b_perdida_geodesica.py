"""Ablación de pérdidas geodésicas, protocolo registrado 5dbba92."""
import json
import os
import time
from pathlib import Path

import numpy as np

from . import utah2002_protocolo as P
from .utah2002_tikhonov import _factor, _reconstruir, metricas

BASE = Path(__file__).resolve().parents[1]
GRUPOS = ('Control', 'I1', 'I2', 'I3')
KS = (16, 32, 64)
TASAS = (0.1, 0.2)


def numero_perdidos(K, p):
    return int(np.floor(p * K + 0.5))


def perdida_contigua(S, D, centro, n):
    S = np.asarray(S)
    return S[np.lexsort((S, D[centro, S]))[:n]]


def patrones(A, D, S, p, lambda0):
    n = numero_perdidos(len(S), p)
    AS = A[S]
    h = np.einsum('ij,ij->i', AS, np.linalg.solve(AS.T @ AS + lambda0 * np.eye(A.shape[1]), AS.T).T)
    informativos = S[np.argsort(-h, kind='stable')[:n]]
    resultado = []
    for j in range(5):
        seed = 12345 + j
        centro = int(np.random.default_rng(seed).choice(S))
        contigua = perdida_contigua(S, D, centro, n)
        aleatoria = np.random.default_rng(seed).choice(S, size=n, replace=False)
        resultado.extend([('contigua', j, centro, contigua), ('aleatoria', j, None, aleatoria)])
    resultado.append(('informativa', 0, None, informativos))
    return resultado


def main():
    inicio = time.perf_counter()
    originales = json.loads((BASE / 'docs/resultados/comparacion_completa.json').read_text())['resultados']
    geo = P.geometria_electrodos(os.environ['UTAH2002_DIR'])
    datos = P.cargar_datos(os.environ['UTAH2002_DIR'], GRUPOS)
    registros, reconstrucciones = [], 0
    for K in KS:
        for metodo in P.METODOS:
            for seed in (range(5) if metodo == 'aleatorio' else (0,)):
                rs = {r['prueba']: r for r in originales if r['K'] == K and r['metodo'] == metodo and r['seed'] == seed}
                if set(rs) != set(GRUPOS):
                    raise ValueError('faltan registros originales')
                S = np.array(rs[GRUPOS[0]]['indices'])
                if any(not np.array_equal(S, r['indices']) for r in rs.values()):
                    raise ValueError('selección original cambia entre pliegues')
                for p in TASAS:
                    for tipo, j, centro, perdidos in patrones(geo['A'], geo['D'], S, p, geo['lambda0']):
                        restantes = np.setdiff1d(S, perdidos)
                        factor = _factor(geo['A'][restantes])
                        for f in GRUPOS:
                            r = rs[f]
                            Y, X = datos[f]
                            met = metricas(_reconstruir(factor, Y[restantes], r['principal']['lambda']), X)
                            registros.append({'K': K, 'metodo': metodo, 'seed': seed, 'pliegue': f, 'p': p,
                                'tipo': tipo, 'patron': j, 'centro': centro, 'perdidos': perdidos.tolist(),
                                'lambda': r['principal']['lambda'], 're': met['re'], 'cc': met['cc'],
                                're_intacto': r['principal']['re'], 'cc_intacto': r['principal']['cc'],
                                'delta_re': met['re'] - r['principal']['re']})
                            reconstrucciones += 1
            print('B', K, metodo, round(time.perf_counter()-inicio, 1), flush=True)
    resumen, decision = {}, {}
    for K in KS:
        resumen[str(K)], decision[str(K)] = {}, {}
        for p in TASAS:
            resumen[str(K)][str(p)] = {}
            for metodo in P.METODOS:
                por_fold = {}
                for f in GRUPOS:
                    filas = [r for r in registros if r['K'] == K and r['p'] == p and r['metodo'] == metodo and r['pliegue'] == f]
                    valores = {t: {m: float(np.mean([r[m] for r in filas if r['tipo'] == t])) for m in ('re', 'cc', 'delta_re')} for t in ('contigua', 'aleatoria', 'informativa')}
                    valores['exceso_contiguo_aleatorio'] = valores['contigua']['delta_re'] - valores['aleatoria']['delta_re']
                    valores['exceso_contiguo_informativo'] = valores['contigua']['delta_re'] - valores['informativa']['delta_re']
                    por_fold[f] = valores
                resumen[str(K)][str(p)][metodo] = por_fold
                excesos = [por_fold[f]['exceso_contiguo_aleatorio'] for f in GRUPOS]
                media = float(np.mean(excesos))
                positivos = sum(v > 0 for v in excesos)
                decision[str(K)].setdefault(str(p), {})[metodo] = {'exceso_medio': media, 'pliegues_positivos': positivos, 'sensible': bool(media >= .01 and positivos >= 3)}
    salida = {'protocolo_commit': '5dbba92', 'grupos': GRUPOS, 'resultados': registros, 'por_pliegue': resumen,
              'decision': decision, 'numero_reconstrucciones': reconstrucciones, 'tiempo_total_s': time.perf_counter() - inicio}
    (BASE / 'docs/resultados/revision/b_perdida_geodesica.json').write_text(json.dumps(salida, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    print('B terminado', salida['tiempo_total_s'], flush=True)


if __name__ == '__main__':
    main()
