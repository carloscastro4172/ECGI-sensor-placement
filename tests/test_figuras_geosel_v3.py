import json
from pathlib import Path

import numpy as np
import pytest

from tools.figuras_geosel_v3 import detalle_celda
from tools.seleccion_electrodos import asignacion_voronoi, hibrido
from tools.utah2002_protocolo import geometria_electrodos

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope='module')
def detalle():
    geo = geometria_electrodos(ROOT / 'Dataset/Utah-2002-05-15')
    return geo, detalle_celda(geo)


def test_celda_y_ganancia_independiente(detalle):
    geo, (centros, dueno, elegidos, d) = detalle
    counts = np.bincount(dueno, minlength=32)
    assert d['celda'] == min(np.flatnonzero(counts == counts.max()), key=lambda i: centros[i])
    assert len(d['candidatos']) == counts.max()
    A = geo['A']
    prev = A[d['anteriores']]
    M = np.eye(A.shape[1]) * (np.sum(A * A) / 192) + prev.T @ prev
    a = A[d['elegido']]
    independiente = np.log1p(a @ np.linalg.solve(M, a))
    assert independiente == pytest.approx(d['ganancias'][np.flatnonzero(d['candidatos'] == d['elegido'])[0]], rel=1e-11)
    assert d['elegido'] in hibrido(A, 32, geo['D'], seed=0, lambda0=geo['lambda0'])
    candidatos = d['candidatos']
    ganancias_independientes = np.array([np.log1p(A[i] @ np.linalg.solve(M, A[i])) for i in candidatos])
    assert candidatos[np.argmax(ganancias_independientes)] == d['elegido']
    assert ganancias_independientes.max() == pytest.approx(d['ganancias'].max(), rel=1e-11)
    assert np.array_equal(np.sort(elegidos), hibrido(A, 32, geo['D'], seed=0, lambda0=geo['lambda0']))


def test_manifiesto():
    data = json.loads((ROOT / 'docs/paper_v3/figuras/manifiesto.json').read_text())
    for name in ('F2_geosel', 'F6_calibracion_compacta'):
        assert data[name]['script'] == 'tools/figuras_geosel_v3.py'
        assert data[name]['fuentes_sha256']
        assert (ROOT / 'docs/paper_v3/figuras' / (name + '.pdf')).exists()
        assert (ROOT / 'docs/paper_v3/figuras/preview' / (name + '.png')).exists()
