import os
from pathlib import Path
import numpy as np
import pytest
from scipy.io import savemat
from tools.utah2002_io import load_bem, load_geometria, load_sesion

ROOT = os.environ.get('UTAH2002_DIR')
DATASET = pytest.mark.skipif(not ROOT or not Path(ROOT).is_dir(), reason='UTAH2002_DIR no disponible')


def test_campo_ausente(tmp_path):
    (tmp_path / 'Mats').mkdir()
    savemat(tmp_path / 'Mats/utah_1.mat', {'dataStruct': {'egmRAW': np.zeros((2, 599))}})
    with pytest.raises(KeyError, match='ecgRAW'):
        load_sesion(tmp_path, 'utah_1')


def test_dimensiones_invalidas(tmp_path):
    (tmp_path / 'Mats').mkdir()
    savemat(tmp_path / 'Mats/utah_1.mat', {'dataStruct': {'ecgRAW': np.zeros((2, 191)), 'egmRAW': np.zeros((2, 599))}})
    with pytest.raises(ValueError, match='192'):
        load_sesion(tmp_path, 'utah_1')


@DATASET
def test_datos():
    assert load_bem(ROOT).shape == (192, 599)
    geometria = load_geometria(ROOT)
    assert {'node', 'face'} <= geometria['cage'].keys()
    assert {'pts', 'fac'} <= geometria['tank_192'].keys()
