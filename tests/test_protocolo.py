import numpy as np
import pytest

from tools import utah2002_protocolo as P
from tools.utah2002_particiones import pliegues, runs_de, cargar_manifiesto, verificar_hashes
from tools import seleccion_electrodos as se

GRUPOS = ['Control', 'I1', 'I2', 'I3']


def _geo(seed=0, n=12, m=30):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(n, m))
    p = rng.uniform(size=(n, 2))
    D = np.linalg.norm(p[:, None] - p[None], axis=2)
    return {'A': A, 'D': D, 'lambda0': float(np.sum(A * A) / n)}


def _datos(geo, seed=1, frames=40):
    rng = np.random.default_rng(seed)
    out = {}
    for g in GRUPOS:
        X = rng.normal(size=(geo['A'].shape[1], frames))
        Y = geo['A'] @ X + 0.05 * rng.normal(size=(geo['A'].shape[0], frames))
        out[g] = (Y, X)
    return out


def test_pliegues_grupo_de_prueba_nunca_en_entrenamiento_ni_validacion_interna():
    for prueba, info in pliegues(GRUPOS).items():
        assert prueba not in info['entrenamiento']
        for v, par in info['interno'].items():
            assert prueba not in par['ajuste']
            assert v != prueba
            assert v in info['entrenamiento'] and v not in par['ajuste']
            assert set(par['ajuste']) | {v} == set(info['entrenamiento'])


def test_lambda_no_depende_de_los_datos_del_grupo_de_prueba():
    geo = _geo()
    datos = _datos(geo)
    base = P.evaluar_pliegue(geo, datos, 'dopt', 4, 0, 'I1', ['Control', 'I2', 'I3'])
    datos_alterados = dict(datos)
    rng = np.random.default_rng(99)
    datos_alterados['I1'] = (rng.normal(size=datos['I1'][0].shape) * 50, rng.normal(size=datos['I1'][1].shape))
    otro = P.evaluar_pliegue(geo, datos_alterados, 'dopt', 4, 0, 'I1', ['Control', 'I2', 'I3'])
    assert base['principal']['lambda'] == otro['principal']['lambda']


def test_seleccion_no_depende_de_los_datos():
    geo = _geo()
    S1, _ = P.seleccion(geo, 'hibrido', 4, 0)
    S2, _ = P.seleccion(geo, 'hibrido', 4, 0)
    assert np.array_equal(S1, S2)
    # ningún selector recibe datos: la firma no admite Y, X ni grupos
    for f in se.SELECTORES.values():
        import inspect
        assert not {'Y', 'X', 'datos', 'grupo'} & set(inspect.signature(f).parameters)


def test_prueba_dentro_de_entrenamiento_falla():
    geo = _geo()
    with pytest.raises(ValueError):
        P.evaluar_pliegue(geo, _datos(geo), 'aleatorio', 3, 0, 'I1', ['I1', 'I2'])


def test_perdida_aleatoria_quita_la_fraccion_pedida():
    S = np.arange(10)
    Sr = P._perdida_aleatoria(S, 0.2)
    assert len(Sr) == 8 and set(Sr) <= set(S)


def test_perdida_informativa_quita_mayor_apalancamiento():
    geo = _geo(seed=3, n=12, m=20)
    S = np.array([0, 1, 2, 3, 4, 5])
    A = geo['A']
    AS = A[S]
    M = AS.T @ AS + 0.1 * np.eye(20)
    h = np.einsum('ij,ij->i', AS, np.linalg.solve(M, AS.T).T)
    quitado = np.setdiff1d(S, P._perdida_informativa(A, S, 1 / 3, 0.1))
    assert len(quitado) == 2
    assert set(quitado) == set(S[np.argsort(-h)[:2]])


def test_resultado_contiene_metricas_y_perdidas():
    geo = _geo()
    r = P.evaluar_pliegue(geo, _datos(geo), 'voronoi', 4, 0, 'I3', ['Control', 'I1', 'I2'])
    for k in ('rmse', 'cc', 're', 't_sel', 't_rec', 'lambda'):
        assert k in r['principal']
    assert set(r['perdida_aleatoria']) == {0.1, 0.2}
    assert set(r['perdida_informativa']) == {0.1, 0.2}


def test_manifiesto_congelado_coincide_con_el_dataset(tmp_path):
    import os
    from pathlib import Path
    root = os.environ.get('UTAH2002_DIR')
    manifest = Path(__file__).resolve().parents[1] / 'tools' / 'utah2002_manifest.json'
    if not root or not Path(root).is_dir():
        pytest.skip('UTAH2002_DIR no disponible')
    m = cargar_manifiesto(manifest)
    assert verificar_hashes(root, m) == []
    assert len(m['runs']) == 29


def test_seleccion_completa_ignora_metodo_y_semilla():
    geo = _geo()
    for metodo in P.METODOS:
        assert np.array_equal(P.seleccion(geo, metodo, len(geo['A']), 42)[0], np.arange(len(geo['A'])))


def test_ampliacion_global(monkeypatch):
    llamadas = []
    def seleccionar(factor, datos, entrenamiento, S, malla):
        llamadas.append(len(malla))
        return float(malla[0])
    monkeypatch.setattr(P, 'elegir_lambda_grupos', seleccionar)
    configuraciones = [(None, None, None, None)] * 2
    lambdas, malla, n = P.elegir_malla_global(configuraciones)
    assert llamadas == [67, 67]
    assert n == 2 and len(malla) == 67 and len(lambdas) == 2


def test_metricas_por_run_y_pareadas():
    from tools.correr_piloto2 import resumir
    geo = _geo()
    datos = _datos(geo)
    r = P.evaluar_pliegue(geo, datos, 'voronoi', 4, 0, 'I3', GRUPOS[:3],
                           perdidas=(), runs_prueba=[(27, 15), (28, 25)])
    assert [x['n_frames'] for x in r['principal']['por_run']] == [15, 25]
    r2 = dict(r, metodo='dopt', principal=dict(r['principal'], re=r['principal']['re'] + 0.1))
    resumen, pares = resumir([r, r2])
    assert len(resumen) == 2 and len(pares) == 1
    assert np.isclose(abs(pares[0]['media']), 0.1)


def test_runs_disjuntos_en_pliegues():
    from tools.utah2002_particiones import GRUPOS
    m = cargar_manifiesto('tools/utah2002_manifest.json')
    def ids(grupos):
        return {r['run'] for r in runs_de(m, grupos)}
    for prueba, info in pliegues(GRUPOS).items():
        for interno in info['interno'].values():
            ajuste = ids(interno['ajuste'])
            validacion = ids([interno['validacion']])
            test = ids([prueba])
            assert not (ajuste & validacion or ajuste & test or validacion & test)


def test_correlacion_cruzada_real():
    import os
    from tools.correr_piloto2 import cargar_runs, correlacion_cruzada
    root = os.environ.get('UTAH2002_DIR')
    if not root:
        pytest.skip('UTAH2002_DIR no disponible')
    runs, _ = cargar_runs(root, GRUPOS)
    assert correlacion_cruzada(runs) <= 0.99
