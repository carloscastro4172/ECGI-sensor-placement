"""Métricas post hoc de subconjuntos guardados, sin cargar señales de prueba.

Ejecutar desde la raíz: OPENBLAS_NUM_THREADS=1 python -m tools.geometria_electrodos
"""
import csv
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull, QhullError
from scipy.stats import wasserstein_distance
from . import utah2002_protocolo as protocolo
from .correr_tikhonov_ponderado import area_vertices, distancias_a_vertices, malla_torso

BASE = Path(__file__).resolve().parents[1]
ROOT = BASE / 'Dataset/Utah-2002-05-15'
OUT = BASE / 'docs/resultados/geometria'
NSGA = BASE / 'docs/resultados/nsga2_piloto.json'
KS = (16, 32, 64)


def _metricas(cobertura, entre, areas_celdas, puntos, volumen_torso, pares_referencia):
    d = entre.copy()
    np.fill_diagonal(d, np.inf)
    pares = entre[np.triu_indices(len(entre), 1)]
    try:
        volumen = ConvexHull(puntos).volume if len(puntos) >= 4 else 0.0
    except QhullError:
        volumen = 0.0
    return {'cobertura_media': float(cobertura.mean()), 'fill_distance': float(cobertura.max()),
            'separacion_minima': float(d.min()), 'vecino_medio': float(d.min(axis=1).mean()),
            'cv_voronoi': float(areas_celdas.std() / areas_celdas.mean()),
            'fidelidad_distancias': float(wasserstein_distance(pares, pares_referencia) / pares_referencia.mean()),
            'volumen_relativo': float(volumen / volumen_torso)}


def metricas_desde_malla(S, dv, D, areas, vertices, idx, volumen, pares):
    dist = dv[S]
    celdas = np.bincount(np.argmin(dist, axis=0), weights=areas, minlength=len(S))
    return _metricas(dist.min(axis=0), D[np.ix_(S, S)], celdas, vertices[idx[S]], volumen, pares)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    V, F = malla_torso(ROOT)
    geo = protocolo.geometria_electrodos(ROOT)
    dv = distancias_a_vertices(V, F, geo['idx'])
    assert np.allclose(dv[:, geo['idx']], geo['D']) and np.isfinite(dv).all()
    areas = area_vertices(V, F)
    volumen = ConvexHull(V).volume
    pares = geo['D'][np.triu_indices(192, 1)]
    data = json.loads(NSGA.read_text())
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=BASE, text=True).strip()
    hashes = {str(p.relative_to(BASE)): sha(p) for p in (ROOT / 'Meshes/tank_771_closed.mat', ROOT / 'Forward_Transforms/BEM_forward_transformation_measured_surface.mat', NSGA)}
    fecha = datetime.now(timezone.utc).isoformat()
    entries, rows = [], []
    def add(method, k, fold, seed, S, archivo, clave):
        S = np.sort(np.asarray(S, dtype=int))
        assert 2 <= len(S) <= k and len(set(S)) == len(S) and np.all((0 <= S) & (S < 192))
        entries.append({'metodo': method, 'K': k, 'pliegue': fold, 'semilla': seed,
                        'indices': S.tolist(), 'archivo_origen': archivo, 'clave_origen': clave,
                        'sha256': hashes, 'commit': commit, 'fecha_utc': fecha})
        return metricas_desde_malla(S, dv, geo['D'], areas, V, geo['idx'], volumen, pares)
    for k in KS:
        for method in ('aleatorio', 'voronoi', 'dopt', 'hibrido'):
            seeds = range(20) if method == 'aleatorio' else [0]
            ms = []
            for seed in seeds:
                S = protocolo.seleccion(geo, method, k, seed)[0]
                ms.append(add(method, k, 'geom', seed, S, 'tools/utah2002_protocolo.py', 'seleccion → seleccion_electrodos.seleccionar'))
            rows.append({'metodo': method, 'K': k, 'pliegue': 'geom', 'n_subconjuntos': len(ms), **{key: float(np.mean([m[key] for m in ms])) for key in ms[0]}})
        for fold, info in data['pliegues'].items():
            frente = info['frente']
            pos, item = min(((i, x) for i, x in enumerate(frente) if x['K'] <= k), key=lambda pair: pair[1]['re_entrenamiento'])
            S = item['indices']
            assert len(S) == item['K']
            m = add('nsga2', k, fold, data['semilla'], S, str(NSGA.relative_to(BASE)), f'pliegues.{fold}.frente[{pos}].indices')
            rows.append({'metodo': 'nsga2', 'K': k, 'pliegue': fold, 'n_subconjuntos': 1, **m})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'manifiesto.json').write_text(json.dumps({'subconjuntos': entries}, indent=2, ensure_ascii=False) + '\n')
    with (OUT / 'metricas.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys()); writer.writeheader(); writer.writerows(rows)
    ref = next(r for r in rows if r['metodo'] == 'hibrido' and r['K'] == 32)
    n = [r for r in rows if r['metodo'] == 'nsga2' and r['K'] == 32]
    for key in ('cobertura_media', 'fill_distance', 'cv_voronoi'):
        avg = np.mean([r[key] for r in n]); print(key, 'NSGA-II', avg, 'híbrido', ref[key], 'límite', 1.1 * ref[key], 'cumple', avg <= 1.1 * ref[key])
    print('filas', len(rows), 'subconjuntos', len(entries))


if __name__ == '__main__':
    main()
