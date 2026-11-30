"""Particiones congeladas Utah-2002: leave-one-group-out externo y anidado.

El manifiesto registra cada archivo crudo (ruta relativa y SHA-256) y las
asignaciones de pliegue. Solo lectura del dataset.
"""
import hashlib
import json
from pathlib import Path

from .utah2002_runs import RUNS, _paths

GRUPOS = list(RUNS)


def hash_archivo(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for bloque in iter(lambda: f.read(1 << 20), b''):
            h.update(bloque)
    return h.hexdigest()


def pliegues(grupos=GRUPOS):
    """Para cada grupo externo: entrenamiento (resto), prueba y pliegues internos.

    El grupo de prueba no aparece en ningún pliegue interno. El interno es
    leave-one-group-out sobre el conjunto de entrenamiento externo.
    """
    grupos = list(grupos)
    externo = {}
    for prueba in grupos:
        entrenamiento = [g for g in grupos if g != prueba]
        interno = {v: [g for g in entrenamiento if g != v] for v in entrenamiento}
        externo[prueba] = {'entrenamiento': entrenamiento, 'prueba': prueba,
                           'interno': {v: {'ajuste': a, 'validacion': v} for v, a in interno.items()}}
    return externo


def construir_manifiesto(root):
    root = Path(root)
    runs = []
    for g in GRUPOS:
        for r in RUNS[g]:
            tp, cp = _paths(root, g, r)
            runs.append({'grupo': g, 'run': r,
                         'torso': str(tp.relative_to(root)), 'cage': str(cp.relative_to(root)),
                         'sha256_torso': hash_archivo(tp), 'sha256_cage': hash_archivo(cp)})
    return {'version': 1, 'dataset': 'Utah-2002-05-15', 'grupos': GRUPOS,
            'runs': runs, 'pliegues': pliegues()}


def guardar_manifiesto(root, destino):
    manifiesto = construir_manifiesto(root)
    Path(destino).write_text(json.dumps(manifiesto, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    return manifiesto


def cargar_manifiesto(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def verificar_hashes(root, manifiesto):
    """Devuelve la lista de runs cuyo SHA-256 actual no coincide con el manifiesto."""
    root = Path(root)
    malos = []
    for r in manifiesto['runs']:
        for clave, ruta in (('sha256_torso', r['torso']), ('sha256_cage', r['cage'])):
            if hash_archivo(root / ruta) != r[clave]:
                malos.append((r['grupo'], r['run'], ruta))
    return malos


def runs_de(manifiesto, grupos):
    grupos = set(grupos)
    return [r for r in manifiesto['runs'] if r['grupo'] in grupos]
