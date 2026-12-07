"""Ejecuta el protocolo electrofisiológico fijado sobre los runs originales."""
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from . import electrofisiologia as E
from . import utah2002_protocolo as P
from .utah2002_io import load_geometria
from .utah2002_runs import RUNS, load_run
from .utah2002_tikhonov import reconstruir, metricas as metricas_reconstruccion

ROOT = Path('Dataset/Utah-2002-05-15')
DEST = Path('docs/resultados')
GRUPOS = ('Control', 'I1', 'I2', 'I3')
KS = (16, 32, 64)


def media(v):
    v = [x for x in v if x is not None]
    return float(np.mean(v)) if v else None


def main():
    inicio = time.perf_counter()
    salida = DEST / 'electrofisiologia_logo.json'
    if salida.exists():
        raise FileExistsError(salida)
    protocolo = DEST / 'revision/protocolo_electrofisiologia.md'
    esperado = (DEST / 'revision/protocolo_electrofisiologia.sha256').read_text().split()[0]
    actual = hashlib.sha256(protocolo.read_bytes()).hexdigest()
    if actual != esperado:
        raise ValueError('el protocolo no coincide con su hash')
    comp = json.loads((DEST / 'comparacion_completa.json').read_text())['resultados']
    historias = [json.loads((DEST / f'nsga2_historia/2obj_s{s}.json').read_text()) for s in range(5)]
    geo = P.geometria_electrodos(ROOT)
    cage = load_geometria(ROOT)['cage']
    vertices = np.asarray(cage['node'], float).T
    caras = np.asarray(cage['face'], int).T - 1
    dist = E.distancias_malla(vertices, caras)
    datos, detecciones = {}, {}
    for grupo in GRUPOS:
        latidos = []
        for run in RUNS[grupo]:
            d = load_run(ROOT, grupo, run)
            picos = E.picos_r(d['torso'])
            detecciones[f'{grupo}/{run}'] = picos.tolist()
            for p in picos:
                latidos.append((d['torso'][:, p-50:p+101], d['cage'][:, p-50:p+101]))
        if not latidos:
            raise ValueError(f'sin latidos detectados en {grupo}')
        datos[grupo] = latidos
    st_control = np.array([E.mapas(x)[1] for _, x in datos['Control']])
    referencia = st_control.mean(axis=0)
    residuos = st_control - referencia
    umbral = 3 * np.median(np.abs(residuos - np.median(residuos)))
    registros = []
    cache = {}
    for grupo in GRUPOS:
        for metodo in ('aleatorio', 'voronoi', 'dopt', 'hibrido', 'nsga2', 'completo'):
            for k in ((192,) if metodo == 'completo' else KS):
                seeds = range(20) if metodo == 'aleatorio' else range(5) if metodo == 'nsga2' else (0,)
                for seed in seeds:
                    if metodo == 'nsga2':
                        sol = min((r for r in historias[seed][grupo] if r['K'] <= k), key=lambda r: r['re_entrenamiento'])
                        ids, lam = np.array(sol['indices'], int), sol['lambda']
                    else:
                        key = (metodo, k, seed)
                        if key not in cache:
                            cache[key] = P.seleccion(geo, metodo, k, seed)[0]
                        ids = cache[key]
                        reg = next(r for r in comp if r['metodo'] == metodo and r['K'] == k and r['seed'] == seed and r['prueba'] == grupo)
                        lam = reg['principal']['lambda']
                    valores = {k: [] for k in ('AT_mae_ms', 'AT_corr', 'ST_mae_mv', 'ST_corr', 'loc_error_mm')}
                    vacios = {'medida': 0, 'reconstruida': 0, 'sin_camino': 0}
                    for y, x in datos[grupo]:
                        h = reconstruir(geo['A'][ids], y[ids], lam)
                        at, st = E.mapas(x)
                        ah, sh = E.mapas(h)
                        ma, ms = E.metricas(at, ah), E.metricas(st, sh)
                        for nombre, valor in [('AT_mae_ms', ma['mae']), ('AT_corr', ma['corr']), ('ST_mae_mv', ms['mae']), ('ST_corr', ms['corr'])]:
                            valores[nombre].append(valor)
                        if grupo != 'Control':
                            loc, ns = E.localizacion(st, sh, referencia, umbral, vertices, dist)
                            if not ns[0]: vacios['medida'] += 1
                            if not ns[1]: vacios['reconstruida'] += 1
                            if loc is None and all(ns): vacios['sin_camino'] += 1
                            valores['loc_error_mm'].append(loc)
                    registros.append({'metodo': metodo, 'K': k, 'pliegue': grupo, 'semilla': seed, 'lambda': lam, 'n_sensores': int(len(ids)), 'n_latidos': len(datos[grupo]), **{n: media(v) for n, v in valores.items()}, 'n_validos': {n: sum(x is not None for x in v) for n, v in valores.items()}, 'zonas_vacias': vacios, 'loc_null_motivo': 'Control no tiene localización' if grupo == 'Control' else ('sin zonas válidas o sin camino' if media(valores['loc_error_mm']) is None else None)})
                print(grupo, metodo, k, 'completo', flush=True)
    agregados = []
    for metodo in ('aleatorio', 'voronoi', 'dopt', 'hibrido', 'nsga2', 'completo'):
        for k in ((192,) if metodo == 'completo' else KS):
            rs = [r for r in registros if r['metodo'] == metodo and r['K'] == k]
            resumen = {}
            for nombre in ('AT_mae_ms', 'AT_corr', 'ST_mae_mv', 'ST_corr', 'loc_error_mm'):
                folds = {g: media([r[nombre] for r in rs if r['pliegue'] == g]) for g in GRUPOS}
                resumen[nombre] = {'media': media(folds.values()), 'por_pliegue': folds, 'n_pliegues_validos': sum(x is not None for x in folds.values())}
            agregados.append({'metodo': metodo, 'K': k, 'metricas': resumen})
    out = {'protocolo_sha256': actual, 'n_canales_excluidos': 0, 'canales_excluidos': [], 'detecciones_por_run': detecciones, 'umbral_st_mv': float(umbral), 'registros': registros, 'agregados': agregados, 'duracion_s': time.perf_counter() - inicio}
    with salida.open('x', encoding='utf8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')
    print('tiempo', out['duracion_s'], flush=True)


if __name__ == '__main__':
    main()
