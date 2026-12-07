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


def test_rutas_parametrizadas_sin_cambiar_predeterminado():
    from tools.correr_conformal_separacion import rutas_salida
    assert [p.name for p in rutas_salida()] == ['conformal_separacion.json', 'conformal_separacion.log']
    assert [p.name for p in rutas_salida(16)] == ['conformal_separacion_K16.json', 'conformal_separacion_K16.log']
    assert [p.name for p in rutas_salida(64)] == ['conformal_separacion_K64.json', 'conformal_separacion_K64.log']
    with pytest.raises(ValueError):
        rutas_salida(0)


@pytest.mark.parametrize('externo', ('Control', 'I1', 'I2', 'I3'))
def test_rotacion_separa_y_excluye_externo(externo):
    from tools.conformal_separacion import verificar_particion
    grupos = ('Control', 'I1', 'I2', 'I3')
    runs = {g: [(i, {}) for i in range(4)] for g in grupos if g != externo}
    s, c = dividir_runs(runs, externo=externo)
    verificar_particion(runs, s, c, externo)
    assert all(s[g] == [1, 3] and c[g] == [0, 2] for g in runs)
    with pytest.raises(AssertionError):
        verificar_particion(runs | {externo: [(0, {})]}, s, c, externo)
    with pytest.raises(AssertionError):
        verificar_particion(runs, s | {externo: [0]}, c, externo)


def test_rutas_rotadas():
    from tools.correr_conformal_separacion import rutas_salida
    assert [p.name for p in rutas_salida(32, 'Control')] == ['conformal_rotado_Control_K32.json', 'conformal_rotado_Control_K32.log']


def test_factor_escala_admite_rotacion_y_rechaza_externo():
    from tools.correr_etapa2_diagnostico4 import calibrar
    pred = {g: [(np.array([1.]), np.array([1.]))] for g in ('I1', 'I2', 'I3')}
    assert calibrar(pred, externo='Control') == pytest.approx(1.)
    with pytest.raises(AssertionError):
        calibrar(pred | {'Control': pred['I1']}, externo='Control')
