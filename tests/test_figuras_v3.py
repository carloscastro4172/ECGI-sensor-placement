import json
from pathlib import Path

import numpy as np
import pytest

from tools import figuras_paper_v2 as figuras
from tools.figuras_f1_gmsh import datos_f1


@pytest.fixture(scope='module')
def geo():
    return figuras.protocolo.geometria_electrodos(figuras.ROOT)


def test_frame_mediano(geo):
    comp = figuras.read_json('docs/resultados/comparacion_completa.json')
    x, recs, frame = datos_f1(comp, geo)
    norms = np.linalg.norm(x, axis=0)
    valido = norms > 0
    medio = np.mean([np.linalg.norm(recs[m][:, valido] - x[:, valido], axis=0) / norms[valido] for m in recs], axis=0)
    esperado = np.flatnonzero(valido)[np.argmin(abs(medio - np.median(medio)))]
    assert frame == esperado == 502
    assert all(np.isfinite(recs[m][:, frame]).all() for m in recs)


def test_celdas_y_ganancia(geo):
    centros, dueno, elegidos, ganancias = figuras.detalle_celdas(geo)
    assert len(set(elegidos)) == 32
    for i, (ids, g) in enumerate(ganancias):
        assert dueno[elegidos[i]] == i
        assert elegidos[i] == ids[np.argmax(g)]
    assert np.array_equal(np.sort(elegidos), figuras.protocolo.seleccion(geo, 'hibrido', 32, 0)[0])


def test_nsga_re_y_cc(geo):
    data = figuras.nsga_datos(geo)
    assert abs(np.mean(data[32]['re']) - 0.4486) < 0.0001
    assert all(np.isfinite(data[k]['cc']).all() for k in (16, 32, 64))
    reference = json.loads(Path('docs/resultados/canales_limpios.json').read_text())['pliegues']
    for i, fold in enumerate(('Control', 'I1', 'I2', 'I3')):
        assert abs(data[32]['re'][i] - reference[fold]['nsga2_32']) < 1e-4
