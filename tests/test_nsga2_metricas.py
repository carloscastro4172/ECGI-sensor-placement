import numpy as np
import pytest
from tools import correr_nsga2_metricas as M
from tools.utah2002_tikhonov import reconstruir, metricas


def test_reevaluacion_y_comprobacion_re():
    a = np.array([[1., .2, .1], [.1, .5, .8]])
    y = np.array([[1., 2.], [.5, 3.]])
    x = np.array([[.1, .2], [.2, .4], [.3, .5]])
    esperado = metricas(reconstruir(a, y, .1), x)
    sol = {'indices': [0, 1], 'K': 2, 'lambda': .1, 're_prueba': esperado['re']}
    assert M.reevaluar(a, y, x, sol) == pytest.approx(esperado)
    sol['re_prueba'] += 1e-6
    with pytest.raises(ValueError, match='RE'):
        M.reevaluar(a, y, x, sol)
