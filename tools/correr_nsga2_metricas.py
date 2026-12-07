"""Reevaluar frentes guardados, sin volver a ejecutar NSGA-II."""
import json
import os
import time
from pathlib import Path

import numpy as np

from .utah2002_io import load_bem
from .utah2002_particiones import cargar_manifiesto, verificar_hashes
from .utah2002_protocolo import datos_grupo
from .utah2002_tikhonov import metricas, reconstruir

BASE = Path(__file__).resolve().parents[1]
DEST = BASE / 'docs/resultados'


def reevaluar(a, y, x, solucion):
    indices = np.asarray(solucion['indices'], dtype=int)
    if len(indices) != solucion['K'] or len(np.unique(indices)) != len(indices):
        raise ValueError('índices de sensores inválidos')
    resultado = metricas(reconstruir(a[indices], y[indices], solucion['lambda']), x)
    if not np.isfinite(list(resultado.values())).all() or abs(resultado['re'] - solucion['re_prueba']) > 1e-9:
        raise ValueError(f"RE no reproducido: {resultado['re']} vs {solucion['re_prueba']}")
    return resultado


def main():
    inicio = time.perf_counter()
    salida = DEST / 'nsga2_robusto_metricas.json'
    if salida.exists():
        raise FileExistsError(salida)
    root = os.environ['UTAH2002_DIR']
    if verificar_hashes(root, cargar_manifiesto(BASE / 'tools/utah2002_manifest.json')):
        raise ValueError('dataset no coincide con manifiesto')
    original = json.loads((DEST / 'nsga2_robusto.json').read_text())
    a = load_bem(root)
    pliegues = {}
    max_diferencia = 0.
    for grupo, contenido in original['pliegues'].items():
        y, x = datos_grupo(root, grupo)
        frente = []
        for i, sol in enumerate(contenido['frente']):
            try:
                m = reevaluar(a, y, x, sol)
            except ValueError as exc:
                raise ValueError(f'{grupo} solución {i}: {exc}') from exc
            max_diferencia = max(max_diferencia, abs(m['re'] - sol['re_prueba']))
            frente.append({**sol, 'metricas_prueba': m})
            if (i + 1) % 20 == 0:
                print(f'{grupo}: {i + 1}/{len(contenido["frente"])}', flush=True)
        pliegues[grupo] = {'frente': frente}
        print(f'{grupo}: completo ({len(frente)} soluciones)', flush=True)
    resultado = {'estado': 'completo', 'tolerancia_re': 1e-9, 'diferencia_re_maxima': max_diferencia,
                 'pliegues': pliegues, 'tiempo_total_s': time.perf_counter() - inicio}
    with salida.open('x', encoding='utf8') as f:
        json.dump(resultado, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')
    print(f"Estado completo; tiempo {resultado['tiempo_total_s']:.2f}s", flush=True)


if __name__ == '__main__':
    main()
