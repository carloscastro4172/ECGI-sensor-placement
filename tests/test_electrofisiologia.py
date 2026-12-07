import numpy as np
import pytest
from tools import electrofisiologia as E


def test_at_y_st_sinteticos():
    x = np.zeros((3, 151))
    for i in range(3):
        x[i, 45 + i:] = -5
        x[i, 111:121] = i + 1
    at, st = E.mapas(x)
    assert np.array_equal(at, np.array([-7, -6, -5]) * 1000 / 1024)
    assert np.array_equal(st, np.array([1., 2., 3.]))


def test_deteccion_determinista_y_finitud():
    t = np.zeros((3, 500))
    t[:, 200] = 10
    assert np.array_equal(E.picos_r(t), E.picos_r(t))
    assert E.picos_r(t).tolist() == [200]
    m = E.metricas(np.arange(3.), np.arange(3.) + 1)
    assert m['mae'] == 1 and m['corr'] == pytest.approx(1)
    assert E.metricas(np.ones(3), np.ones(3))['corr'] is None
