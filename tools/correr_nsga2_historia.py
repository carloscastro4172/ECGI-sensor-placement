"""Repite NSGA-II (2 o 3 objetivos) guardando la población de cada generación, para varias semillas.

Uso: UTAH2002_DIR=... python -m tools.correr_nsga2_historia --variante 2obj --semilla 0
Con semilla 0 reproduce el esquema de nsga2_piloto.json (2obj) y nsga2_robusto.json (3obj):
un único rng para los 4 pliegues en el mismo orden y minimize(seed=semilla).
"""
import argparse
import json
import os
import time

import numpy as np

from . import correr_nsga2 as N
from . import correr_nsga2_robusto as R
from . import utah2002_protocolo as P

SALIDA = N.DESTINO / 'nsga2_historia'


def main():
    from .correr_piloto2 import cargar_runs
    from .utah2002_particiones import cargar_manifiesto, pliegues

    ap = argparse.ArgumentParser()
    ap.add_argument('--variante', choices=('2obj', '3obj'), required=True)
    ap.add_argument('--semilla', type=int, required=True)
    a = ap.parse_args()

    root = os.environ['UTAH2002_DIR']
    grupos = cargar_manifiesto(N.BASE / 'tools/utah2002_manifest.json')['grupos']
    geo = P.geometria_electrodos(root)
    _, datos = cargar_runs(root, grupos)
    stats = {g: N.estadisticos(*datos[g]) for g in datos}
    rng = np.random.default_rng(a.semilla)
    arrays, frentes = {}, {}
    for prueba, info in pliegues(grupos).items():
        t0 = time.perf_counter()
        ent = [stats[g] for g in info['entrenamiento']]
        hist = []
        if a.variante == '2obj':
            X = N.nsga2(geo, ent, rng, semilla=a.semilla, historia=hist)
            frente = [N.evaluar(geo['A'], np.flatnonzero(x), ent, stats[prueba]) for x in X]
        else:
            X = N.nsga2(geo, ent, rng, objetivos=R.objetivos(geo['A'], ent), n_obj=3, semilla=a.semilla, historia=hist)
            frente = [R.evaluar(geo, np.flatnonzero(x), ent, stats[prueba]) for x in X]
        arrays[f'F_{prueba}'] = np.array(hist)
        arrays[f'X_{prueba}'] = X
        frentes[prueba] = sorted(frente, key=lambda r: r['K'])
        print(f'{a.variante} s{a.semilla} {prueba}: {len(hist)} generaciones, {time.perf_counter() - t0:.0f} s', flush=True)
    SALIDA.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(SALIDA / f'{a.variante}_s{a.semilla}.npz', **arrays)
    (SALIDA / f'{a.variante}_s{a.semilla}.json').write_text(json.dumps(frentes, indent=1) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
