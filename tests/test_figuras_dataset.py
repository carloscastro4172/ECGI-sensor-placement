import os
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(os.environ.get('UTAH2002_DIR', Path(__file__).resolve().parents[1] / 'Dataset/Utah-2002-05-15'))
pytest.importorskip('pyvista')
pytestmark = pytest.mark.skipif(not (ROOT / 'Meshes/cage.mat').exists(), reason='requiere Utah-2002')


def test_datos_y_frame_descriptivo():
    from tools.figuras_dataset_utah2002 import datos, frame_descriptivo, _escala
    d = datos(ROOT)
    assert d['X'].shape == (599, 518) and d['Y'].shape == (192, 518)
    f, c = frame_descriptivo(d['X'], d['Y'])
    sx, sy = d['X'].std(0), d['Y'].std(0)
    s = np.minimum(sx / sx.max(), sy / sy.max())
    assert f == int(np.argmax(s)) and c['puntuacion'] == s.max() > c['puntuacion_f502']
    for v in (d['X'][:, f], d['Y'][:, f], d['X'][:, 502], d['Y'][:, 502]):
        assert abs(v).max() <= _escala(v) < abs(v).max() + 0.1 + 1e-9


def test_figura_cage_vistas_comparte_escala_y_barra(monkeypatch):
    import matplotlib.pyplot as plt
    from tools import figuras_dataset_utah2002 as figuras

    llamadas = []
    barras = []
    d = {'cage_V': np.array([[0, -2, -3], [1, 2, 3]]), 'X': np.array([[0.2], [-0.4]])}
    def render(d, f, vector, vlim, escala, foco):
        llamadas.append((f, vector, vlim, escala, foco.copy()))
        return np.ones((40, 30, 4))
    def guardar(fig, nombre):
        assert [ax.get_title() for ax in fig.axes] == ['View from +x', 'View from −x']
        assert nombre == 'dataset_cage_vistas_f0'
        plt.close(fig)
        return [nombre]
    monkeypatch.setattr(figuras, 'render_cage_vista', render)
    monkeypatch.setattr(figuras, '_barra', lambda fig, rect, vlim, etiqueta, orient, cmap: barras.append((vlim, etiqueta, orient, cmap)))
    monkeypatch.setattr(figuras, '_guardar', guardar)
    assert figuras.figura_cage_vistas(d, 0, {'cage': 0.4}) == ['dataset_cage_vistas_f0']
    assert [v[1] for v in llamadas] == [(1, 0, 0), (-1, 0, 0)]
    assert llamadas[0][3] == llamadas[1][3]
    np.testing.assert_array_equal(llamadas[0][4], llamadas[1][4])
    assert all(v[2] == 0.4 for v in llamadas)
    assert barras == [(0.4, 'Potential (mV)', 'horizontal', 'coolwarm')]
