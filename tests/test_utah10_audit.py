import hashlib
import os
from pathlib import Path

import numpy as np
import pytest
from scipy.io import savemat
from tools.utah10_audit import auditar

ROOT = os.environ.get('UTAH10_DIR')
needs = pytest.mark.skipif(not ROOT, reason='UTAH10_DIR no definido')


@needs
def test_conteos_190():
    r = auditar(ROOT)
    for mod in ('Sock_', 'Tank_', 'Needles_'):
        assert r['total_por_modalidad'][mod] == 190
        assert r['conteos'][mod]['Control'] == 19
        assert sum(v for k, v in r['conteos'][mod].items() if k != 'Control') == 171


@needs
def test_incidencias_vacias_y_sin_inf():
    r = auditar(ROOT)
    assert r['incidencias'] == []
    assert r['inf_total'] == 0
    for mod in ('Sock_', 'Tank_', 'Needles_'):
        print(f"{mod} NaN: {sum(n for p, n in r['nan_por_registro'] if Path(p).parent.name == mod)}")


@needs
def test_dataset_sin_modificar():
    def hashes(root):
        result = {}
        for p in Path(root).rglob('*'):
            if p.is_file():
                h = hashlib.sha256()
                with p.open('rb') as f:
                    for chunk in iter(lambda: f.read(1024 * 1024), b''):
                        h.update(chunk)
                result[str(p)] = h.hexdigest()
        return result
    before = hashes(ROOT)
    auditar(ROOT)
    assert hashes(ROOT) == before


def test_auditoria_reporta_datos_no_finitos_y_errores(tmp_path):
    for intervention in ('I1', 'I2', 'I3', 'I4'):
        for mod in ('Sock_', 'Tank_', 'Needles_'):
            (tmp_path / f'Interventions/{intervention}-test/{intervention}_Time_Signals/{mod}').mkdir(parents=True)
    for mod in ('Sock_', 'Tank_', 'Needles_'):
        (tmp_path / f'Interventions/Control_Recordings/I1-Control/{mod}').mkdir(parents=True)
    folder = tmp_path / 'Interventions/I1-test/I1_Time_Signals/Sock_'
    ts = dict(potvals=np.array([[np.nan, np.inf], [0, 1]]), numleads=2, numframes=2,
              samplefrequency=1, averagemethod=1, selframes=[1, 2], startframe=1,
              baselinewidth=1, gain=[1, 1], leadinfo=[1, 2])
    savemat(folder / 'a.mat', {'ts': ts})
    (folder / 'b.mat').write_bytes(b'bad')
    r = auditar(tmp_path)
    assert r['conteos']['Sock_']['I1'] == 2
    assert r['inf_total'] == 1
    assert r['nan_por_registro'][0][1] == 1
    assert len(r['incidencias']) == 2
