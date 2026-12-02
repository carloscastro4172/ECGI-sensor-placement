"""E1 (revisión): NSGA-II frente al arreglo completo (192), por pliegue y semilla.

Solo análisis de resultados existentes (nsga2_historia/2obj_s{0..4}.json y canales_limpios.json).
Regla de elección de NSGA-II (igual que correr_nsga2.py): entre individuos con K <= k, el de
menor RE de entrenamiento; el RE de prueba se lee de ese individuo. No reentrena nada.

Ejecutar desde la raíz: /home/carlos/.venvs/ecgi/bin/python tools/revision_e1_nsga2_vs_completo.py
"""
import json
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parents[1]
HIST = BASE / 'docs/resultados/nsga2_historia'
OUT = BASE / 'docs/resultados/revision/e1_nsga2_vs_completo.json'
PLIEGUES = ('Control', 'I1', 'I2', 'I3')
KS = (16, 32, 64)

# RE de prueba del arreglo completo (192) por pliegue: mismo protocolo, ver comparacion_completa.json
completo = json.load(open(BASE / 'docs/resultados/canales_limpios.json'))['pliegues']
base192 = np.array([completo[p]['completo'] for p in PLIEGUES])

resumen = {'base192_por_pliegue': dict(zip(PLIEGUES, base192.round(5).tolist())),
           'base192_media': float(base192.mean()), 'semillas': {}}
for seed in range(5):
    d = json.load(open(HIST / f'2obj_s{seed}.json'))
    filas = {}
    for k in KS:
        re_p = []
        for p in PLIEGUES:
            frente = d[p]
            elegido = min((r for r in frente if r['K'] <= k), key=lambda r: r['re_entrenamiento'])
            re_p.append(elegido['re_prueba'])
        re_p = np.array(re_p)
        filas[k] = {'re_prueba_por_pliegue': dict(zip(PLIEGUES, re_p.round(5).tolist())),
                    'media': float(re_p.mean()),
                    'diferencia_vs_192_por_pliegue': dict(zip(PLIEGUES, (re_p - base192).round(5).tolist())),
                    'pliegues_mejor_que_192': int((re_p < base192).sum())}
    resumen['semillas'][seed] = filas

# Comprobación de canalización: la semilla 0 debe coincidir con nsga2_32 de canales_limpios.json
ref0 = np.array([completo[p]['nsga2_32'] for p in PLIEGUES])
resumen['comprobacion_semilla0_K32_max_abs_dif'] = float(np.max(np.abs(
    np.array([resumen['semillas'][0][32]['re_prueba_por_pliegue'][p] for p in PLIEGUES]) - ref0)))

for k in KS:
    medias = [resumen['semillas'][s][k]['media'] for s in range(5)]
    resumen[f'K{k}_media_entre_semillas'] = float(np.mean(medias))
    resumen[f'K{k}_rango_medias_semillas'] = [float(min(medias)), float(max(medias))]
    resumen[f'K{k}_diferencias_todas_semillas_pliegues'] = [
        v for s in range(5) for v in resumen['semillas'][s][k]['diferencia_vs_192_por_pliegue'].values()]

OUT.write_text(json.dumps(resumen, indent=1, ensure_ascii=False))
for k in KS:
    print(f"K={k}: media entre semillas {resumen[f'K{k}_media_entre_semillas']:.4f}, "
          f"rango de medias {[round(x, 4) for x in resumen[f'K{k}_rango_medias_semillas']]}")
print('base192 media', round(resumen['base192_media'], 4))
print('comprobacion semilla 0 K=32 (max |dif|):', resumen['comprobacion_semilla0_K32_max_abs_dif'])
