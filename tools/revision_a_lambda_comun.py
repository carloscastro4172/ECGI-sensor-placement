"""Ablación de regularización común, protocolo registrado 5dbba92."""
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


def elegir_lambda_comun(factor, datos, entrenamiento, malla):
    """Regla registrada (protocolo A, erratum 2d682c4): RE de Frobenius por grupo, media sobre grupos."""
    errores = []
    for grupo in entrenamiento:
        Y, X = datos[grupo]
        proyeccion = factor[0].T @ Y
        norma = np.linalg.norm(X)
        if norma == 0:
            raise ValueError(f'referencia nula en grupo {grupo}')
        errores.append([float(np.linalg.norm(_reconstruir(factor, None, lam, proyeccion=proyeccion) - X) / norma) for lam in malla])
    return float(malla[np.argmin(np.mean(errores, axis=0))])


def main():
    inicio = time.perf_counter()
    originales = json.loads((BASE / 'docs/resultados/comparacion_completa.json').read_text())['resultados']
    geo = P.geometria_electrodos(os.environ['UTAH2002_DIR'])
    datos = P.cargar_datos(os.environ['UTAH2002_DIR'], GRUPOS)
    factor = _factor(geo['A'])
    lambdas = {f: elegir_lambda_comun(factor, datos, [g for g in GRUPOS if g != f], P.LAMBDAS) for f in GRUPOS}
    print('lambda común', lambdas, flush=True)
    registros = []
    for r in originales:
        if r['K'] not in KS or r['metodo'] not in P.METODOS:
            continue
        S = np.array(r['indices'])
        Y, X = datos[r['prueba']]
        m = metricas(_reconstruir(_factor(geo['A'][S]), Y[S], lambdas[r['prueba']]), X)
        registros.append({'metodo': r['metodo'], 'K': r['K'], 'seed': r['seed'], 'pliegue': r['prueba'],
                          'lambda_individual': r['principal']['lambda'], 'lambda_comun': lambdas[r['prueba']],
                          're_comun': m['re'], 'cc_comun': m['cc'], 're_individual': r['principal']['re'], 'cc_individual': r['principal']['cc']})
    resumen = {}
    for K in KS:
        resumen[str(K)] = {}
        for metodo in P.METODOS:
            resumen[str(K)][metodo] = {}
            for f in GRUPOS:
                rs = [r for r in registros if r['K'] == K and r['metodo'] == metodo and r['pliegue'] == f]
                vals = {x: float(np.mean([r[x] for r in rs])) for x in ('re_comun', 'cc_comun', 're_individual', 'cc_individual')}
                vals.update(delta_re=vals['re_comun'] - vals['re_individual'], delta_cc=vals['cc_comun'] - vals['cc_individual'])
                resumen[str(K)][metodo][f] = vals
    decision = {}
    for K in KS:
        res = resumen[str(K)]
        comparaciones = {}
        for m in ('voronoi', 'dopt'):
            dif = {modo: {f: res['hibrido'][f]['re_' + modo] - res[m][f]['re_' + modo] for f in GRUPOS} for modo in ('individual', 'comun')}
            medias = {modo: float(np.mean(list(v.values()))) for modo, v in dif.items()}
            comparaciones[m] = {'diferencia_geosel_menos_referencia': dif, 'medias': medias, 'cambio_signo_media': bool(medias['individual'] * medias['comun'] < 0)}
        delta = [res['hibrido'][f]['delta_re'] for f in GRUPOS]
        n = sum(abs(v) >= 0.01 for v in delta)
        decision[str(K)] = {'comparaciones': comparaciones, 'pliegues_cambio_absoluto_geosel_ge_001': n,
                            'sensible': bool(n >= 3 or any(c['cambio_signo_media'] for c in comparaciones.values()))}
    salida = {'protocolo_commit': '5dbba92', 'grupos': GRUPOS, 'lambda_comun': lambdas,
              'definicion_lambda_comun': 'argmin sobre la malla de la media, sobre los grupos de entrenamiento, del RE de Frobenius por grupo con K=192 (regla de elegir_lambda_grupos; erratum 2d682c4)',
              'definicion_re_comparacion': 'norma de Frobenius del error / norma de Frobenius de la referencia, como comparacion_completa.json',
              'resultados': registros, 'por_pliegue': resumen, 'decision': decision,
              'numero_reconstrucciones': {'evaluacion': len(registros), 'seleccion_lambda': 4 * 3 * len(P.LAMBDAS)},
              'tiempo_total_s': time.perf_counter() - inicio}
    (BASE / 'docs/resultados/revision/a_lambda_comun.json').write_text(json.dumps(salida, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    print('A terminado', salida['tiempo_total_s'], flush=True)


if __name__ == '__main__':
    main()
