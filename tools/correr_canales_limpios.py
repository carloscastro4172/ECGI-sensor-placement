"""Paso 1 tras el piloto NSGA-II: ¿su ventaja es solo descartar canales malos?

Regla fija (umbral elegido a priori, no ajustado con RE), calculada solo con los grupos de
entrenamiento externos del pliegue:
  - residuo del modelo directo r_i = ||Y_i - A_i X|| / ||Y_i||  -> malo si r_i > mediana + 3·MAD
  - correlación mediana con los 4 vecinos geodésicos c_i         -> malo si c_i < mediana - 3·MAD
Luego se repiten 'completo' y 'hibrido' sobre el universo limpio. Ejecutar con UTAH2002_DIR.
"""
import json
import os

import numpy as np

from . import utah2002_protocolo as P
from . import seleccion_electrodos as se
from .correr_nsga2 import BASE, DESTINO, KS_REF, aptitud, estadisticos, re_lambdas

UMBRAL_MAD = 3.0


def _atipicos(v, lado):
    mad = 1.4826 * np.median(np.abs(v - np.median(v)))
    return v > np.median(v) + UMBRAL_MAD * mad if lado == 'alto' else v < np.median(v) - UMBRAL_MAD * mad


def canales_malos(A, D, datos_ent):
    Y = np.concatenate([y for y, _ in datos_ent], axis=1)
    X = np.concatenate([x for _, x in datos_ent], axis=1)
    residuo = np.linalg.norm(Y - A @ X, axis=1) / np.linalg.norm(Y, axis=1)
    Yc = Y - Y.mean(axis=1, keepdims=True)
    Yc /= np.linalg.norm(Yc, axis=1, keepdims=True)
    vecinos = np.argsort(D, axis=1, kind='stable')[:, 1:5]
    corr = np.array([np.median(Yc[i] @ Yc[vecinos[i]].T) for i in range(len(Y))])
    return np.flatnonzero(_atipicos(residuo, 'alto') | _atipicos(corr, 'bajo'))


def main():
    from .correr_piloto2 import cargar_runs
    from .utah2002_particiones import cargar_manifiesto, pliegues

    root = os.environ['UTAH2002_DIR']
    grupos = cargar_manifiesto(BASE / 'tools/utah2002_manifest.json')['grupos']
    geo = P.geometria_electrodos(root)
    A, D = geo['A'], geo['D']
    _, datos = cargar_runs(root, grupos)
    stats = {g: estadisticos(*datos[g]) for g in datos}
    nsga = json.load(open(DESTINO / 'nsga2_piloto.json'))['pliegues']

    def re_prueba(S, ent, prueba):
        _, lam = aptitud(A, S, ent, P.LAMBDAS)
        return float(re_lambdas(A, S, [stats[prueba]], np.array([lam]))[0, 0])

    salida = {'umbral_mad': UMBRAL_MAD, 'pliegues': {}}
    for prueba, info in pliegues(grupos).items():
        ent = [stats[g] for g in info['entrenamiento']]
        malos = canales_malos(A, D, [datos[g] for g in info['entrenamiento']])
        limpio = np.setdiff1d(np.arange(192), malos)
        r = {'malos': malos.tolist(), 'completo': re_prueba(np.arange(192), ent, prueba),
             'completo_limpio': re_prueba(limpio, ent, prueba)}
        for k in KS_REF:
            r[f'hibrido_{k}'] = re_prueba(P.seleccion(geo, 'hibrido', k, 0)[0], ent, prueba)
            sub = se.hibrido(A[limpio], k, D[np.ix_(limpio, limpio)], lambda0=geo['lambda0'])
            r[f'hibrido_limpio_{k}'] = re_prueba(limpio[sub], ent, prueba)
            frente = [f for f in nsga[prueba]['frente'] if f['K'] <= k]
            r[f'nsga2_{k}'] = min(frente, key=lambda f: f['re_entrenamiento'])['re_prueba']
        salida['pliegues'][prueba] = r
        print(f'{prueba}: {len(malos)} malos {malos.tolist()}  completo {r["completo"]:.3f} -> limpio {r["completo_limpio"]:.3f}')
    print(f'\n{"":10s}' + ''.join(f'{k:>8d}' for k in KS_REF))
    for nombre in ('hibrido', 'hibrido_limpio', 'nsga2'):
        print(f'{nombre:16s}' + ''.join(f'{np.mean([p[f"{nombre}_{k}"] for p in salida["pliegues"].values()]):8.3f}' for k in KS_REF))
    for nombre in ('completo', 'completo_limpio'):
        print(f'{nombre:16s}{np.mean([p[nombre] for p in salida["pliegues"].values()]):8.3f}')
    (DESTINO / 'canales_limpios.json').write_text(json.dumps(salida, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
