"""F3 (revisión): verificación de la matriz de transferencia medida frente al BEM independiente (E4).

Recalcula la matriz independiente con las funciones de tools/revision_e4_bem.py (no guardadas en
disco por E4) y comprueba que sus métricas coinciden con docs/resultados/revision/e4_bem.json
antes de dibujar. Añade la entrada F3_bem a docs/archivo/paper_v2/figuras/manifiesto.json.

Limitación: el panel d muestra la CC por run de E4; no incluye la permutación de control porque
E4 no la calculó (no se inventa).

Ejecutar desde la raíz:
  UTAH2002_DIR=Dataset/Utah-2002-05-15 /home/carlos/.venvs/ecgi/bin/python -m tools.figuras_f3_bem
"""
import json

import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
import numpy as np
from scipy.io import loadmat

from .figuras_paper_v2 import BASE, COLORS, OUT, ROOT, save, sources
from .correr_tikhonov_ponderado import malla_torso
from .revision_e4_bem import electrode_indices, grid, transfer
from .utah2002_io import load_bem

E4_JSON = BASE / 'docs/resultados/revision/e4_bem.json'
TOL = 1e-6


def matriz_independiente():
    cage = loadmat(ROOT / 'Meshes/cage.mat', squeeze_me=True, struct_as_record=False)['cage']
    vi, fi = np.asarray(cage.node, float).T, np.asarray(cage.face, int).T - 1
    vo, fo = malla_torso(ROOT)
    indices, _ = electrode_indices(ROOT)
    return transfer(grid(vi, fi), grid(vo, fo), np.eye(len(vi)))[indices]


def comprobar(independiente, medida, ref):
    diff = independiente - medida
    cc_mediana = np.median([np.corrcoef(a, b)[0, 1] for a, b in zip(independiente, medida)])
    recalculado = {'frobenius_relativo': np.linalg.norm(diff) / np.linalg.norm(medida),
                   'pearson_mediana_filas': cc_mediana,
                   'max_diferencia': np.max(np.abs(diff))}
    for k, v in recalculado.items():
        if abs(v - ref['metricas'][k]) > TOL:
            raise RuntimeError(f'{k}: recalculado {v} != JSON {ref["metricas"][k]}')
    return recalculado


def main():
    ref = json.loads(E4_JSON.read_text())
    medida = load_bem(ROOT)
    independiente = matriz_independiente()
    recalculado = comprobar(independiente, medida, ref)

    fig, ax = plt.subplots(2, 2, figsize=(6.5, 5.6))
    a, b, c, d = ax[0, 0], ax[0, 1], ax[1, 0], ax[1, 1]

    # a) elementos: medida frente a independiente
    x, y = medida.ravel(), independiente.ravel()
    a.scatter(x, y, s=1, alpha=0.15, color=COLORS['hibrido'], edgecolors='none', rasterized=True)
    lim = [min(x.min(), y.min()), max(x.max(), y.max())]
    a.plot(lim, lim, ls='--', color='black', lw=0.8)
    a.set(xlabel='A medida (SCIRun)', ylabel='A independiente (bempp-cl)',
          title=f'a  Elementos · fro. {recalculado["frobenius_relativo"]:.3f}')

    # b) suma de filas
    filas = np.arange(medida.shape[0])
    b.plot(filas, medida.sum(axis=1), 'o', mfc='none', color='#666666', ms=4, label='Medida')
    b.plot(filas, independiente.sum(axis=1), '.', color=COLORS['hibrido'], ms=3, label='Independiente')
    b.axhline(1, ls='--', color='black', lw=0.8)
    b.set(xlabel='Fila (electrodo)', ylabel='Suma de la fila', title='b  Suma de filas')
    b.legend(loc='lower left', frameon=False)

    # c) convergencia de las esferas
    esferas = ref['esferas']
    n = np.array([e['nodes'] for e in esferas], float)
    l0 = np.array([e['error_l0'] for e in esferas])
    l1 = np.array([e['error_l1'] for e in esferas])
    c.loglog(n, l0, 'o-', color=COLORS['voronoi'], label='ℓ=0')
    c.loglog(n, l1, 's-', color=COLORS['dopt'], label='ℓ=1')
    guia = l0[0] * (n / n[0]) ** -1.0
    c.loglog(n, guia, ':', color='black', lw=0.8, label='pendiente −1 en N (∝ h²)')
    c.set_xticks(n, [str(int(v)) for v in n]); c.xaxis.set_minor_formatter(NullFormatter())
    c.set(xlabel='Nodos de la esfera N', ylabel='Error relativo', title='c  Convergencia BEM')
    c.legend(loc='lower left', frameon=False)

    # d) CC por run: medida frente a independiente
    runs = list(ref['runs'].keys())
    xs = np.arange(len(runs))
    cc_med = [ref['runs'][r]['medida'] for r in runs]
    cc_ind = [ref['runs'][r]['independiente'] for r in runs]
    d.plot(xs, cc_med, 'o', color='#666666', label='Medida')
    d.plot(xs, cc_ind, '^', color=COLORS['hibrido'], label='Independiente')
    d.set_xticks(xs, [r.replace('/', ' ') for r in runs], rotation=30, ha='right')
    d.set(ylabel='CC espacial por instante (mediana)', title='d  Correlación por run')
    d.legend(loc='lower left', frameon=False)

    fig.tight_layout()
    save(fig, 'F3_bem')

    datos = {'K':192,'fuente_matriz_independiente':'tools/revision_e4_bem.py (recalculada, comprobada contra e4_bem.json)',
             'recalculado_frente_json':{k: float(v) for k, v in recalculado.items()},
             'tolerancia_abs':TOL,
             'esferas':[{'nodes':int(e['nodes']),'error_l0':e['error_l0'],'error_l1':e['error_l1']} for e in esferas],
             'cc_runs':{r:ref['runs'][r] for r in runs},
             'limitacion':'Sin permutación de control: E4 no la calculó. Convergencia de esferas: 3 niveles.'}
    return datos


if __name__ == '__main__':
    datos = main()
    manifiesto_path = OUT / 'manifiesto.json'
    manifiesto = json.loads(manifiesto_path.read_text())
    manifiesto['F3_bem'] = {'script': 'tools/figuras_f3_bem.py',
                            'fuentes_sha256': sources([E4_JSON, ROOT / 'Meshes/cage.mat',
                                                       ROOT / 'Meshes/tank_771_closed.mat',
                                                       ROOT / 'Forward_Transforms/BEM_forward_transformation_measured_surface.mat']),
                            'parametros_y_cifras': datos}
    manifiesto_path.write_text(json.dumps(manifiesto, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps(datos['recalculado_frente_json'], indent=1))
