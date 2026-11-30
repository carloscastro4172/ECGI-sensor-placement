import os
from pathlib import Path

import numpy as np
import pytest
from scipy.io import savemat

from tools.utah2002_runs import listar_runs, load_run

ROOT = os.environ.get('UTAH2002_DIR')


def write_pair(root, n=4, m=4):
    for kind, prefix, channels, frames in [('Torso', 'ts', 192, n), ('Cage', 'cage', 599, m)]:
        path = root / 'Interventions' / 'Control' / kind / f'rsm15may02-{prefix}-0003.mat'
        path.parent.mkdir(parents=True, exist_ok=True)
        savemat(path, {'ts': {'potvals': np.ones((channels, frames)), 'label': 'test', 'numframes': frames}})


def test_synthetic_raw_pair_and_missing_file(tmp_path):
    write_pair(tmp_path)
    result = load_run(tmp_path, 'Control', 3)
    assert result['torso'].shape == (192, 4)
    assert result['cage'].shape == (599, 4)
    assert result['label'] == 'test' and result['numframes'] == 4
    with pytest.raises(FileNotFoundError, match='0004'):
        load_run(tmp_path, 'Control', 4)


def test_mismatched_frames_names_both_files(tmp_path):
    write_pair(tmp_path, 4, 5)
    with pytest.raises(ValueError, match=r'rsm15may02-ts-0003.mat.*rsm15may02-cage-0003.mat'):
        load_run(tmp_path, 'Control', 3)


@pytest.mark.skipif(not ROOT, reason='UTAH2002_DIR no configurada')
def test_real_runs():
    assert listar_runs(ROOT) == {'Control': list(range(3, 9)), 'I1': list(range(9, 19)), 'I2': list(range(19, 23)), 'I3': list(range(27, 36))}
    data = load_run(ROOT, 'Control', 3)
    assert data['torso'].shape[0] == 192 and data['cage'].shape[0] == 599
    assert data['torso'].shape[1] == data['cage'].shape[1]
