import json
from pathlib import Path

import numpy as np

from tools.figuras_paper_v2 import agg


def test_cifras_y_pliegues():
    path = Path('docs/resultados/comparacion_completa.json')
    data = json.loads(path.read_text())
    for method, k, expected in [('hibrido', 32, .487), ('aleatorio', 32, .529), ('completo', 192, .452)]:
        metric = agg(data, method, k, 're')
        assert round(metric['media'], 3) == expected
        assert len(metric['por_fold']) == 4
        assert np.isclose(metric['media'], np.mean(list(metric['por_fold'].values())))
