import numpy as np
import pytest
from tools import utah2002_runs_tikhonov as target


def test_lambda_is_chosen_only_from_validation(monkeypatch):
    monkeypatch.setattr(target, 'listar_runs', lambda root: {'Control': [3], 'I1': [9], 'I2': [19], 'I3': [27]})
    monkeypatch.setattr(target, 'load_bem', lambda root: np.eye(2))
    data = {'I1': {'torso': np.array([[1., 2.], [2., 1.]]), 'cage': np.array([[.5, 1.], [1., .5]])},
            'Control': {'torso': np.array([[1., 2.], [2., 1.]]), 'cage': np.array([[.1, .2], [.2, .1]])}}
    monkeypatch.setattr(target, 'load_run', lambda root, group, run: data[group])
    result = target.evaluar_grupo_prueba('', 'Control', ['I1'], [0.01, 1., 9.])
    assert result['lam'] == 1.
    assert result['rmse'] == pytest.approx(np.sqrt(np.mean((data['Control']['torso'] / 2 - data['Control']['cage']) ** 2)))
    with pytest.raises(ValueError, match='prueba'):
        target.evaluar_grupo_prueba('', 'Control', ['Control'], [1.])
