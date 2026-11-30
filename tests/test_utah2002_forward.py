import numpy as np
import pytest
from tests.test_utah2002_io import ROOT, DATASET
from tools.utah2002_io import load_bem
from tools.utah2002_runs import load_run
from tools.utah2002_forward import validar_directo


def test_modelo_exacto():
    rng = np.random.default_rng(5)
    a = rng.normal(size=(8, 12))
    egm = rng.normal(size=(20, 12))
    result = validar_directo(2 * (a @ egm.T).T, egm, a)
    assert result['alpha'] == pytest.approx(2)
    assert result['rel_err_escalado'] < 1e-12
    assert result['corr_mediana'] == pytest.approx(1)


@DATASET
@pytest.mark.parametrize('group,run', [('Control', 3), ('I1', 9), ('I2', 19), ('I3', 27)])
def test_directo_real(group, run):
    s = load_run(ROOT, group, run)
    result = validar_directo(s['torso'].T, s['cage'].T, load_bem(ROOT))
    assert result['corr_mediana'] > .98
    assert result['corr_control'] < .3
