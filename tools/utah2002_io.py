"""Carga de señales y geometría Utah-2002 sin preprocesado."""
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from .scirun_mat import read_dense_double


def load_sesion(root, nombre):
    if nombre not in {f'utah_{i}' for i in range(1, 5)}:
        raise ValueError('nombre de sesión inválido')
    path = Path(root) / 'Mats' / f'{nombre}.mat'
    data = loadmat(path, struct_as_record=False, squeeze_me=True)
    if 'dataStruct' not in data:
        raise KeyError('dataStruct')
    data = data['dataStruct']
    for field in ('ecgRAW', 'egmRAW'):
        if not hasattr(data, field):
            raise KeyError(field)
    ecg, egm = np.asarray(data.ecgRAW), np.asarray(data.egmRAW)
    if ecg.ndim != 2 or ecg.shape[1] != 192:
        raise ValueError('ecgRAW debe tener 192 canales')
    if egm.ndim != 2 or egm.shape[1] != 599:
        raise ValueError('egmRAW debe tener 599 canales')
    if ecg.shape[0] != egm.shape[0]:
        raise ValueError('ecgRAW y egmRAW deben tener el mismo número de muestras')
    return {'ecg': ecg, 'egm': egm, 'tags': getattr(data, 'tagsRAW', None), 'path': str(path)}


def load_bem(root):
    matrices = read_dense_double(Path(root) / 'Forward_Transforms' / 'BEM_forward_transformation_measured_surface.mat')
    if len(matrices) != 1:
        raise ValueError('se esperaba una matriz BEM')
    matrix = next(iter(matrices.values()))
    if matrix.shape != (192, 599):
        raise ValueError('la matriz BEM debe tener forma (192, 599)')
    return matrix


def load_geometria(root):
    result = {}
    for name, key in (('cage', 'cage'), ('tank_192', 'tank')):
        data = loadmat(Path(root) / 'Meshes' / f'{name}.mat', struct_as_record=False, squeeze_me=True)[key]
        result[name] = {field: getattr(data, field) for field in data._fieldnames}
    return result
