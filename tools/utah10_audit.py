"""Read-only integrity audit of the raw Utah-10-03-02 recordings."""

from collections import Counter

import numpy as np

from .utah10_io import INTERVENTIONS, MODALITIES, _signal_files, load_registro


def auditar(root):
    expected = {'Sock_': 247, 'Tank_': 192, 'Needles_': 480}
    result = {'conteos': {}, 'total_por_modalidad': {}, 'formas': {},
              'nan_por_registro': [], 'inf_total': 0, 'incidencias': []}
    for modality in MODALITIES:
        counts = result['conteos'][modality] = {}
        shapes = result['formas'][modality] = Counter()
        for intervention in INTERVENTIONS:
            try:
                files = _signal_files(root, modality, intervention)
            except OSError as exc:
                counts[intervention] = 0
                result['incidencias'].append(str(exc))
                continue
            counts[intervention] = len(files)
            for index, path in enumerate(files):
                try:
                    values = load_registro(root, modality, intervention, index)['potvals']
                    shapes[values.shape] += 1
                    result['nan_por_registro'].append((str(path), int(np.isnan(values).sum())))
                    result['inf_total'] += int(np.isinf(values).sum())
                    if values.ndim != 2 or values.shape[0] != expected[modality]:
                        result['incidencias'].append(f'{path}: forma inesperada {values.shape}')
                except Exception as exc:
                    result['incidencias'].append(f'{path}: {type(exc).__name__}: {exc}')
        result['total_por_modalidad'][modality] = sum(counts.values())
    return result
