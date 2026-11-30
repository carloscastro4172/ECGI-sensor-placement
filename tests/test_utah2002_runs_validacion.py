import os
import numpy as np
import pytest
from tools.utah2002_runs import load_run
from tools.utah2002_io import load_bem
from tools.utah2002_runs_validacion import validar_run


def test_directo_sintetico():
    rng = np.random.default_rng(1)
    A = rng.normal(size=(8, 12))
    cage = rng.normal(size=(12, 200))
    result = validar_run(A @ cage, cage, A)
    assert result['corr_mediana'] == pytest.approx(1)
    assert result['rel_err'] == pytest.approx(0)
    assert result['alpha'] == pytest.approx(1)
    assert result['corr_control'] < 0.3


@pytest.mark.skipif(not os.environ.get('UTAH2002_DIR'), reason='UTAH2002_DIR no configurada')
@pytest.mark.parametrize('group,run', [('Control', 3), ('I1', 9), ('I2', 19), ('I3', 27)])
def test_directo_real(group, run):
    root = os.environ['UTAH2002_DIR']
    data = load_run(root, group, run)
    result = validar_run(data['torso'], data['cage'], load_bem(root))
    assert result['corr_mediana'] > 0.9
    assert result['corr_control'] < 0.3


def test_correlacion_excluye_canales_constantes():
    rng = np.random.default_rng(8)
    cage = rng.normal(size=(5, 100))
    torso = cage.copy()
    torso[0] = 1000
    result = validar_run(torso, cage, np.eye(5))
    assert result['corr_mediana'] == pytest.approx(1)
