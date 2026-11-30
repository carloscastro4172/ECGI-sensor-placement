"""Validación directa de un par de señales crudas."""
import numpy as np
from .utah2002_forward import correlacion_espacial, validar_directo


def validar_run(torso, cage, A):
    torso, cage, A = map(np.asarray, (torso, cage, A))
    result = validar_directo(torso.T, cage.T, A)
    pred = A @ cage
    valid = (np.std(torso, axis=1) > 0) & (np.std(pred, axis=1) > 0)
    perm = np.random.default_rng(42).permutation(cage.shape[0])
    result['corr_mediana'] = correlacion_espacial(torso[valid], pred[valid])
    result['corr_control'] = correlacion_espacial(torso[valid], (A @ cage[perm])[valid])
    return result
