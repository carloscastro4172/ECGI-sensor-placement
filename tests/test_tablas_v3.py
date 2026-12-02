import csv
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def numero(x, digits=6):
    return f'{float(x):.{digits}f}'.replace('.', '{,}')


@pytest.fixture(scope='module')
def tablas(tmp_path_factory):
    out = tmp_path_factory.mktemp('tablas')
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
    result = subprocess.run([sys.executable, str(ROOT / 'tools/tablas_paper_v2.py'), '--output-dir', str(out)], cwd=ROOT, env=env, text=True, capture_output=True, check=True)
    return out, {x['id']: x['valores'] for x in map(json.loads, result.stdout.splitlines())}


def comprobar(tablas, archivo, identificador, valores, fila):
    out, impresos = tablas
    assert impresos[identificador] == pytest.approx(valores, abs=1e-6)
    assert fila in (out / archivo).read_text(encoding='utf8')


def test_bem(tablas):
    d = json.loads((ROOT / 'docs/resultados/revision/e4_bem.json').read_text())
    partes = [(tablas[0] / n).read_text(encoding='utf8') for n in ('tabla_bem.tex', 'tabla_esferas.tex', 'tabla_bem_runs.tex')]
    assert all(x.count(r'\begin{table}') == 1 for x in partes)
    tex = ''.join(partes)
    for key in ('frobenius_relativo', 'pearson_mediana_filas'):
        assert numero(d['metricas'][key], 3) in tex
    for key in ('max_diferencia', 'max_medida'):
        assert numero(d['metricas'][key], 4) in tex
    for s in d['esferas']:
        assert tablas[1]['esfera:' + str(s['nodes'])] == pytest.approx([s['nodes'], s['error_l0'], s['error_l1']])
        for key in ('error_l0', 'error_l1'):
            mantissa, exponent = f"{s[key]:.1e}".split('e')
            assert numero(mantissa, 1) + r'\cdot10^{' + str(int(exponent)) + '}' in tex
    for run, v in d['runs'].items():
        assert run.replace('/', ' ') in tex
        assert all(numero(v[key], 4) in tex for key in ('medida', 'independiente'))


def test_geometria(tablas):
    tex = (tablas[0] / 'tabla_geometria.tex').read_text(encoding='utf8')
    with (ROOT / 'docs/resultados/geometria/validacion/unidades.csv').open(encoding='utf8') as f:
        filas = [r for r in csv.DictReader(f) if r['K'] == '32']
    nsga = [float(r['cobertura_media']) for r in filas if r['metodo'] == 'nsga2']
    assert len(nsga) == 20
    for valor in (np.mean(nsga), min(nsga), max(nsga)):
        assert numero(valor, 1) in tex
    assert 'mm' not in tex


def test_ablaciones_coinciden_con_json(tablas):
    out, impresos = tablas
    a = json.loads((ROOT / 'docs/resultados/revision/a_lambda_comun.json').read_text())
    for K in ('16', '32', '64'):
        for metodo in ('hibrido', 'aleatorio', 'voronoi', 'dopt'):
            pf = a['por_pliegue'][K][metodo]
            ind = np.mean([pf[g]['re_individual'] for g in pf])
            com = np.mean([pf[g]['re_comun'] for g in pf])
            assert impresos[f'A:{K}:{metodo}'] == pytest.approx([ind, com, com - ind], abs=1e-6)
    b = json.loads((ROOT / 'docs/resultados/revision/b_perdida_geodesica.json').read_text())
    for K in ('16', '32', '64'):
        for p in ('0.1', '0.2'):
            esperado = [[b['decision'][K][p][m]['exceso_medio'], b['decision'][K][p][m]['pliegues_positivos']] for m in ('aleatorio', 'voronoi', 'dopt', 'hibrido')]
            assert np.allclose(np.array(impresos[f'B:{K}:{p}'], dtype=float), np.array(esperado, dtype=float), atol=1e-6)
    e2 = json.loads((ROOT / 'docs/resultados/revision/e2_perdidas.json').read_text())
    for K in ('16', '32', '64'):
        for metodo in ('hibrido', 'aleatorio', 'voronoi', 'dopt'):
            r = e2['resultados'][K][metodo]
            esperado = [np.mean(r['intacto'])] + [np.mean(r['perdida_informativa'][t]) for t in ('0.1', '0.2', '0.3', '0.4')]
            assert impresos[f'perdida:{K}:{metodo}'] == pytest.approx(esperado, abs=1e-6)


def test_calibracion(tablas):
    d = json.loads((ROOT / 'docs/resultados/revision/e3_calibracion.json').read_text())
    assert (d['prueba_externa']['grupo'], d['prueba_externa']['K'], d['prueba_externa']['semilla']) == ('I1', 32, 0)
    tex = (tablas[0] / 'tabla_calibracion.tex').read_text(encoding='utf8')
    for level in ('50', '90', '95'):
        for method, label in [('aleatorio', 'Aleatorio'), ('voronoi', 'Voronoi'), ('dopt', 'D-óptimo'), ('hibrido', 'GeoSel')]:
            cells = []
            for interval in ('gaussiano', 'escala', 'conformal'):
                value = d['prueba_externa']['agregados'][method][level][interval]['corregido']['media_runs']
                ci = d['bootstrap']['ic95_percentil'][method][level][interval]['cobertura']
                vals = [value['cobertura'], *ci, value['is']]
                assert tablas[1][f'{method}:{level}:{interval}'] == pytest.approx(vals, abs=1e-6)
                cells.append('$' + numero(vals[0], 3) + '\\;[' + '; '.join(numero(x, 3) for x in ci) + '] / ' + numero(vals[3], 3) + '$')
            assert level + r'\% & ' + label + ' & ' + ' & '.join(cells) + r' \\' in tex
