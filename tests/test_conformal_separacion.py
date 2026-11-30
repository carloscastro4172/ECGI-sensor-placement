import copy
import numpy as np
import pytest
from tools.conformal import cuantiles, dividir_runs
from tools.conformal_separacion import predicciones_calibracion, scores_calibracion


def datos():
    rng = np.random.default_rng(42)
    return {g: [(i, {'torso': rng.normal(size=(2, 12)), 'cage': rng.normal(size=(3, 12))}) for i in range(4)] for g in ('Control', 'I2', 'I3')}


def calcular(runs):
    s, c = dividir_runs(runs)
    return scores_calibracion(runs, s, c, np.array([[1., .2, .1], [.1, .5, .8]]), {'a': np.array([0, 1])}, .1, .001)


def test_seleccion_no_afecta_predicciones_ni_cuantiles():
    runs = datos(); s, c = dividir_runs(runs)
    a = np.array([[1., .2, .1], [.1, .5, .8]])
    antes = predicciones_calibracion(runs, s, c, a, {'a': np.array([0, 1])}, .1, .001)
    q = cuantiles(calcular(runs))
    for g in runs:
        for n, r in runs[g]:
            if n in s[g]:
                r['torso'][:] += 500
                r['cage'][:] *= 100
    despues = predicciones_calibracion(runs, s, c, a, {'a': np.array([0, 1])}, .1, .001)
    for g in runs:
        for (n, m, mu, sd), (n2, m2, mu2, sd2) in zip(antes[g], despues[g]):
            assert (n, m) == (n2, m2)
            np.testing.assert_array_equal(mu, mu2); np.testing.assert_array_equal(sd, sd2)
    assert cuantiles(calcular(runs)) == q


def test_cuantiles_cambian_con_calibracion():
    runs = datos(); q = cuantiles(calcular(runs))
    runs['Control'][0][1]['cage'][:] += 100
    assert cuantiles(calcular(runs)) != q


def test_i1_excluido_y_su_alteracion_no_cambia_cuantiles():
    runs = datos(); externo = {'I1': np.array([1.])}; q = cuantiles(calcular(runs))
    externo['I1'][:] = 1e20
    assert cuantiles(calcular(runs)) == q
    with pytest.raises(AssertionError): calcular(runs | {'I1': copy.deepcopy(runs['Control'])})


def test_cuantil_correccion_finita():
    assert cuantiles({'Control': [np.array([1., 2., 3., 4.])]}, [.5])['50'] == {'q': 3., 'n': 4}
