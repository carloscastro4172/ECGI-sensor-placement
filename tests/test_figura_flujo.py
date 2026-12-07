import json

import numpy as np

from tools.figura_flujo import BASE, ROOT, indices_geosel
from tools.seleccion_electrodos import hibrido
from tools.utah2002_protocolo import geometria_electrodos


def test_indices_geosel_son_los_seleccionados_y_registrados():
    geo = geometria_electrodos(ROOT)
    comp = json.loads((BASE / 'docs/resultados/comparacion_completa.json').read_text())
    indices = indices_geosel(geo, comp)
    for k in (16, 32, 64):
        esperado = hibrido(geo['A'], k, geo['D'], lambda0=geo['lambda0'])
        assert len(indices[k]) == k
        np.testing.assert_array_equal(indices[k], esperado)


def test_celdas_y_ganancias_coinciden_con_geosel_y_f2():
    from tools.figura_flujo import datos_seleccion
    from tools.figuras_geosel_v3 import detalle_celda
    from tools.seleccion_electrodos import asignacion_voronoi, _ganancias_dopt

    geo = geometria_electrodos(ROOT)
    centros, dueno, elegidos, detalle = datos_seleccion(geo)
    centros_ref, dueno_ref = asignacion_voronoi(geo['D'], 32)
    _, _, elegidos_ref, detalle_ref = detalle_celda(geo)
    np.testing.assert_array_equal(centros, centros_ref)
    np.testing.assert_array_equal(dueno, dueno_ref)
    np.testing.assert_array_equal(elegidos, elegidos_ref)
    np.testing.assert_array_equal(detalle['candidatos'], detalle_ref['candidatos'])
    matriz = geo['lambda0'] * np.eye(geo['A'].shape[1])
    for i in detalle['anteriores']:
        matriz += np.outer(geo['A'][i], geo['A'][i])
    np.testing.assert_allclose(detalle['ganancias'], _ganancias_dopt(matriz, geo['A'][detalle['candidatos']]))
    assert detalle['elegido'] == detalle_ref['elegido']


def test_soluciones_pareto_son_las_usadas_en_reconstrucciones(monkeypatch):
    from tools.figura_flujo import soluciones_nsga2
    from tools import figuras_f1_gmsh as f1

    frente = json.loads((BASE / 'docs/resultados/nsga2_historia/2obj_s0.json').read_text())['Control']
    comp = json.loads((BASE / 'docs/resultados/comparacion_completa.json').read_text())
    geo = geometria_electrodos(ROOT)
    elegidas = soluciones_nsga2(frente)
    matrices = []
    monkeypatch.setattr(f1, '_factor', lambda a: matrices.append(a.copy()))
    monkeypatch.setattr(f1, '_reconstruir', lambda *args: None)
    for k in (16, 32, 64):
        esperado = min((e for e in frente if e['K'] <= k), key=lambda e: e['re_entrenamiento'])
        assert elegidas[k] == esperado
        matrices.clear()
        f1.reconstrucciones(comp, geo, K=k)
        np.testing.assert_array_equal(matrices[-1], geo['A'][esperado['indices']])


def test_encoding_usa_solucion_real_para_presupuesto_32(monkeypatch):
    from tools import figura_flujo as figura

    frente = json.loads((BASE / 'docs/resultados/nsga2_historia/2obj_s0.json').read_text())['Control']
    soluciones = figura.soluciones_nsga2(frente)
    esperado = min((e for e in frente if e['K'] <= 32), key=lambda e: e['re_entrenamiento'])
    capturado = {}
    def render(d, indices, color):
        capturado.update(indices=indices, color=color)
    monkeypatch.setattr(figura, 'render_budget', render)
    figura.render_encoding({}, soluciones)
    assert capturado['indices'] == esperado['indices']
    assert len(capturado['indices']) == esperado['K'] <= 32
    assert capturado['color'] == figura.PURPLE
