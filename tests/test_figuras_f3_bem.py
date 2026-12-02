"""Comprueba que la matriz independiente recalculada reproduce e4_bem.json (F3)."""
import json
import os
from pathlib import Path

import pytest

ROOT_ENV = os.environ.get('UTAH2002_DIR')
pytestmark = pytest.mark.skipif(not ROOT_ENV, reason='requiere UTAH2002_DIR')


def test_matriz_independiente_reproduce_e4():
    from tools.figuras_f3_bem import E4_JSON, comprobar, matriz_independiente
    from tools.utah2002_io import load_bem
    from tools.figuras_paper_v2 import ROOT
    ref = json.loads(Path(E4_JSON).read_text())
    recal = comprobar(matriz_independiente(), load_bem(ROOT), ref)
    assert set(recal) == {'frobenius_relativo', 'pearson_mediana_filas', 'max_diferencia'}
