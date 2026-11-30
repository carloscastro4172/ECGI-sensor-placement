import os
from pathlib import Path

import numpy as np
import pytest
from scipy.io import savemat
from tools.utah10_io import load_registro, load_bem, load_mallas

ROOT = os.environ.get('UTAH10_DIR')
needs = pytest.mark.skipif(not ROOT, reason='UTAH10_DIR no definido')


@needs
def test_bem_shapes():
    b = load_bem(ROOT)
    assert [b[k].shape for k in ('measured', 'closed', 'transform_closed_sock')] == [(192, 247), (771, 337), (337, 247)]


@needs
def test_mallas_shapes():
    m = load_mallas(ROOT)
    assert [m[k].shape for k in ('torso_pts', 'torso_fac', 'sock_nodes', 'sock_faces')] == [(3, 192), (3, 352), (3, 247), (3, 467)]


@needs
@pytest.mark.parametrize('modality,leads', [('Sock_', 247), ('Tank_', 192), ('Needles_', 480)])
def test_registro_leads_por_modalidad(modality, leads):
    assert load_registro(ROOT, modality, 'I1', 0)['potvals'].shape[0] == leads


@needs
def test_reproducible_y_sin_inf():
    a = load_registro(ROOT, 'Sock_', 'I2', 3)['potvals']
    b = load_registro(ROOT, 'Sock_', 'I2', 3)['potvals']
    np.testing.assert_equal(a, b)
    assert not np.isinf(a).any()


def test_modalidad_ausente_error(tmp_path):
    with pytest.raises(FileNotFoundError, match='Sock_'):
        load_registro(tmp_path, 'Sock_', 'I1', 0)


def test_sin_potvals_key_error(tmp_path):
    folder = tmp_path / 'Interventions/Control_Recordings/I1-Control/Sock_'
    folder.mkdir(parents=True)
    savemat(folder / 'x.mat', {'ts': {'numleads': 1}})
    with pytest.raises(KeyError, match='potvals'):
        load_registro(tmp_path, 'Sock_', 'Control', 0)
