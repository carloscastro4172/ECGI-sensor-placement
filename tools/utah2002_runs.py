"""Carga de pares torso-cage de los runs crudos Utah-2002."""
from pathlib import Path

import numpy as np
from scipy.io import loadmat


RUNS = {'Control': range(3, 9), 'I1': range(9, 19),
        'I2': range(19, 23), 'I3': range(27, 36)}


def _paths(root, grupo, run):
    base = Path(root) / 'Interventions' / grupo
    return (base / 'Torso' / f'rsm15may02-ts-{run:04d}.mat',
            base / 'Cage' / f'rsm15may02-cage-{run:04d}.mat')


def listar_runs(root):
    for grupo, runs in RUNS.items():
        for run in runs:
            for path in _paths(root, grupo, run):
                if not path.is_file():
                    raise FileNotFoundError(path)
    return {grupo: list(runs) for grupo, runs in RUNS.items()}


def load_run(root, grupo, run):
    if grupo not in RUNS or run not in RUNS[grupo]:
        raise ValueError('grupo o run inválido')
    torso_path, cage_path = _paths(root, grupo, run)
    for path in (torso_path, cage_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    torso_ts, cage_ts = (loadmat(path, struct_as_record=False, squeeze_me=True)['ts']
                         for path in (torso_path, cage_path))
    torso, cage = np.asarray(torso_ts.potvals), np.asarray(cage_ts.potvals)
    if torso.ndim != 2 or torso.shape[0] != 192 or cage.ndim != 2 or cage.shape[0] != 599:
        raise ValueError('se esperaban 192 canales de torso y 599 de cage')
    if torso.shape[1] != cage.shape[1]:
        raise ValueError(f'número de frames distinto: {torso_path} y {cage_path}')
    return {'torso': torso, 'cage': cage, 'label': torso_ts.label,
            'numframes': torso.shape[1], 'path_torso': str(torso_path), 'path_cage': str(cage_path)}
