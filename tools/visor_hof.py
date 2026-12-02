"""Genera docs/visor_hof/index.html: visor 3D (three.js) de los individuos del hall of fame de NSGA-II.

Uso: uv run --with numpy --with scipy python -m tools.visor_hof
HoF = no dominados de la población final guardada (2obj: RE de entrenamiento y K; 3obj: además RE robusto).
En 3obj es aproximado: el hall of fame completo no se guardó (crowding descartó individuos del frente).
"""
import json
import os
from pathlib import Path

import numpy as np

from . import analisis_simetria_hof as H

PLANTILLA = H.BASE / 'tools/visor_hof_plantilla.html'
SALIDA = H.BASE / 'docs/visor_hof/index.html'
OBJ = {'2obj': ('re_entrenamiento', 'K'), '3obj': ('re_entrenamiento', 're_entrenamiento_robusto', 'K')}


def no_dominados(F):
    F = np.asarray(F, float)
    return [i for i in range(len(F)) if not any((F[j] <= F[i]).all() and (F[j] < F[i]).any() for j in range(len(F)))]


def hof(variante, frente):
    """Individuos no dominados, sin duplicados, ordenados por K (y RE)."""
    vistos, unicos = set(), []
    for r in frente:
        k = tuple(r['indices'])
        if k not in vistos:
            vistos.add(k)
            unicos.append(r)
    nd = no_dominados([[r[o] for o in OBJ[variante]] for r in unicos])
    return sorted((unicos[i] for i in nd), key=lambda r: (r['K'], r['re_entrenamiento']))


def compacto(r):
    d = {'K': r['K'], 're': round(r['re_entrenamiento'], 4), 'rp': round(r['re_prueba'], 4),
         'lam': float(f'{r["lambda"]:.3g}'), 'idx': sorted(r['indices'])}
    if 're_entrenamiento_robusto' in r:
        d.update(rob=round(r['re_entrenamiento_robusto'], 4), rpa=round(r['re_prueba_perdida_aleatoria'], 4),
                 rpi=round(r['re_prueba_perdida_informativa'], 4))
    return d


def main():
    root = os.environ.get('UTAH2002_DIR', H.BASE / 'Dataset/Utah-2002-05-15')
    T, C, ft, fc = H.marco_completo(root)
    runs, consenso = {}, {}
    for v in OBJ:
        mejores = []
        for s in H.SEMILLAS:
            J = json.load(open(H.HIST / f'{v}_s{s}.json'))
            for g in H.PLIEGUES:
                h = hof(v, J[g])
                runs[f'{v}|{s}|{g}'] = [compacto(r) for r in h]
                mejores.append(min(h, key=lambda r: r['re_entrenamiento']))
        f = np.zeros(len(T))
        for r in mejores:
            f[r['indices']] += 1 / len(mejores)
        consenso[v] = [round(float(x), 3) for x in f]
    # autochequeo: HoF 2obj s0/Control y su menor RE coinciden con el análisis de simetría
    sim = json.load(open(H.RES / 'simetria_hof.json'))['individuos']
    ref = next(i for i in sim if (i['variante'], i['semilla'], i['pliegue']) == ('2obj', 0, 'Control'))
    h0 = runs['2obj|0|Control']
    assert len(h0) == 59, len(h0)
    assert min(h0, key=lambda r: r['re'])['idx'] == sorted(ref['indices'])
    datos = {'tanque': np.round(T, 1).tolist(), 'jaula': np.round(C, 1).tolist(), 'caras_tanque': ft.tolist(),
             'caras_jaula': fc.tolist(), 'corridas': runs, 'consenso': consenso,
             'semillas': list(H.SEMILLAS), 'pliegues': list(H.PLIEGUES)}
    SALIDA.parent.mkdir(parents=True, exist_ok=True)
    SALIDA.write_text(PLANTILLA.read_text(encoding='utf-8').replace('/*DATOS*/null', json.dumps(datos, separators=(',', ':'))),
                      encoding='utf-8')
    n = [len(r) for r in runs.values()]
    print(f'{SALIDA} ({SALIDA.stat().st_size / 1e3:.0f} kB); {len(runs)} corridas, individuos por corrida {min(n)}–{max(n)}')


if __name__ == '__main__':
    main()
