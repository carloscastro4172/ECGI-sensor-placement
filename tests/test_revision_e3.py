import numpy as np
import pytest

from tools import conformal as C
from tools.revision_e3_calibracion import alpha_nominal


def test_alpha_es_uno_menos_nivel():
    assert [alpha_nominal(n) for n in (.5, .9, .95)] == pytest.approx([.5, .1, .05])


def test_intervalo_sintetico():
    x = np.array([0., 1., 3.])
    inferior, superior = C.intervalos(np.array([0., 0., 0.]), np.ones(3), 1.)
    resultado = C.evaluar_intervalo(x, inferior, superior, .5)
    assert resultado['cobertura'] == pytest.approx(2 / 3)
    assert resultado['anchura'] == pytest.approx(2.)
    assert resultado['is'] == pytest.approx(14 / 3)


def test_division_disjunta():
    seleccion, calibracion = C.dividir_runs({'Control': [(i, None) for i in range(10)]})
    assert not set(seleccion['Control']) & set(calibracion['Control'])
    assert set(seleccion['Control']) | set(calibracion['Control']) == set(range(10))
