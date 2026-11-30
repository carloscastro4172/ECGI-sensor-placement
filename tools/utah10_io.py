"""Read Utah-10-03-02 signals, forward matrices and meshes without preprocessing."""

from pathlib import Path

import numpy as np
from scipy.io import loadmat

from .scirun_mat import read_dense_double

MODALITIES = ('Sock_', 'Tank_', 'Needles_')
INTERVENTIONS = ('Control', 'I1', 'I2', 'I3', 'I4')


def _signal_files(root, modality, intervention):
    if modality not in MODALITIES or intervention not in INTERVENTIONS:
        raise ValueError('invalid modality or intervention')
    base = Path(root) / 'Interventions'
    if intervention == 'Control':
        folders = sorted((base / 'Control_Recordings').glob('I*-Control'))
        expected = base / 'Control_Recordings' / 'I*-Control' / modality
        folders = [p / modality for p in folders]
    else:
        parents = sorted(base.glob(f'{intervention}-*'))
        expected = base / f'{intervention}-*' / f'{intervention}_Time_Signals' / modality
        folders = [p / f'{intervention}_Time_Signals' / modality for p in parents]
    if not folders:
        raise FileNotFoundError(f'Signal folder not found: {expected}')
    for folder in folders:
        if not folder.is_dir():
            raise FileNotFoundError(f'Signal folder not found: {folder}')
    return sorted(p for folder in folders for p in folder.glob('*.mat'))


def load_registro(root, modality, intervention, index):
    path = _signal_files(root, modality, intervention)[index]
    data = loadmat(path, struct_as_record=False, squeeze_me=True)
    if 'ts' not in data:
        raise KeyError('ts')
    ts = data['ts']
    fields = ('potvals', 'numleads', 'numframes', 'samplefrequency', 'averagemethod',
              'selframes', 'startframe', 'baselinewidth', 'gain', 'leadinfo')
    result = {}
    for field in fields:
        if not hasattr(ts, field):
            raise KeyError(field)
        result[field] = getattr(ts, field)
    result['potvals'] = np.asarray(result['potvals'], dtype=np.float64)
    result['path'] = str(path)
    return result


def load_bem(root):
    base = Path(root) / 'Forward_Transforms'
    files = {'measured': 'BEM_forward_transformation_measuredlocations.mat',
             'closed': 'BEM_forward_transformation_fullclosedsurfaces.mat',
             'transform_closed_sock': 'datatransform_247toclosedsock.mat'}
    result = {}
    for key, filename in files.items():
        matrices = read_dense_double(base / filename)
        if len(matrices) != 1:
            raise ValueError(f'expected one matrix in {base / filename}')
        result[key] = next(iter(matrices.values()))
    return result


def load_mallas(root):
    base = Path(root) / 'Meshes'
    torso = loadmat(base / 'torso-geom_192node.mat', struct_as_record=False, squeeze_me=True)['geom']
    sock = loadmat(base / '10-03-02_sock_247node.mat', struct_as_record=False, squeeze_me=True)['sock']
    return {'torso_pts': torso.pts, 'torso_fac': torso.fac,
            'sock_nodes': sock.node, 'sock_faces': sock.face}
