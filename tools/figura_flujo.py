"""Publication figure of the Utah-2002 experimental protocol."""
import hashlib
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, Rectangle
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

from . import figuras_dataset_utah2002 as dataset
from .figuras_geosel_v3 import detalle_celda
from .seleccion_electrodos import asignacion_voronoi, hibrido, _ganancias_dopt
from .utah2002_protocolo import geometria_electrodos

BASE = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get('UTAH2002_DIR', BASE / 'Dataset/Utah-2002-05-15')).resolve()
OUT = BASE / 'docs/paper/figuras'
BLUE, GREEN, PURPLE = '#163E59', '#247B68', '#64527D'
PALE, GRAY, INK = '#E8EFF2', '#DCE2E3', '#202020'
KS = (16, 32, 64)


def indices_geosel(geo, comp):
    indices = {}
    for k in KS:
        selected = hibrido(geo['A'], k, geo['D'], lambda0=geo['lambda0'])
        refs = [e['indices'] for e in comp['resultados'] if e['metodo'] == 'hibrido' and e['K'] == k]
        assert refs and all(np.array_equal(selected, ref) for ref in refs), f'GeoSel K={k} differs from results'
        indices[k] = selected
    return indices


def datos_seleccion(geo):
    centros, dueno, elegidos, detalle = detalle_celda(geo, k=32)
    c_ref, d_ref = asignacion_voronoi(geo['D'], 32)
    assert np.array_equal(centros, c_ref) and np.array_equal(dueno, d_ref)
    matriz = geo['lambda0'] * np.eye(geo['A'].shape[1])
    for i in detalle['anteriores']:
        matriz += np.outer(geo['A'][i], geo['A'][i])
    ganancias = _ganancias_dopt(matriz, geo['A'][detalle['candidatos']])
    np.testing.assert_allclose(detalle['ganancias'], ganancias, rtol=1e-12, atol=1e-12)
    assert detalle['elegido'] == detalle['candidatos'][np.argmax(ganancias)]
    assert np.array_equal(np.sort(elegidos), hibrido(geo['A'], 32, geo['D'], lambda0=geo['lambda0']))
    return centros, dueno, elegidos, detalle


def soluciones_nsga2(frente):
    return {k: min((e for e in frente if e['K'] <= k),
                   key=lambda e: e['re_entrenamiento']) for k in KS}


def render_input(d):
    limits = {'torso': dataset._escala(d['Y'][:, 163]), 'cage': dataset._escala(d['X'][:, 163])}
    return dataset.render_modelo(d, 163, dataset.OBLICUA, limits)


def render_budget(d, selected, color=GREEN):
    p = dataset._plotter((600, 800))
    dataset._torso(p, d, .35)
    unselected = np.setdiff1d(np.arange(192), selected)
    dataset._esferas(p, d['el'][unselected], 2.3, color='#8c939a')
    dataset._esferas(p, d['el'][selected], 6.0, color=color)
    dataset._camara(p, (0, 1, 0))
    return dataset._captura(p, margen=5)


def render_encoding(d, soluciones):
    return render_budget(d, soluciones[32]['indices'], PURPLE)


def render_partition(d, geo, centros, elegidos):
    v, faces = d['torso_V'], d['torso_F']
    edges = np.vstack((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    w = np.linalg.norm(v[edges[:, 0]] - v[edges[:, 1]], axis=1)
    graph = coo_matrix((np.r_[w, w], (np.r_[edges[:, 0], edges[:, 1]], np.r_[edges[:, 1], edges[:, 0]])), shape=(len(v), len(v))).tocsr()
    owner = np.argmin(dijkstra(graph, directed=False, indices=geo['idx'][centros]), axis=0)
    cell_faces = np.array([np.bincount(owner[f], minlength=32).argmax() for f in faces])
    mesh = dataset._poly(v, faces)
    p = dataset._plotter((600, 800))
    p.disable_depth_peeling()
    for i in range(32):
        part = mesh.extract_cells(np.flatnonzero(cell_faces == i)).extract_surface(algorithm='dataset_surface')
        p.add_mesh(part, color=plt.get_cmap('tab20')(i % 20)[:3], smooth_shading=True, **dataset.MATERIAL)
    dataset._esferas(p, d['el'][elegidos], 5.0, color=GREEN)
    dataset._camara(p, (0, 1, 0))
    return dataset._captura(p, margen=5)


def image_in(fig, ax, image, bounds):
    x, y, w, h = bounds
    p = ax.get_position()
    rect = [p.x0 + x*p.width, p.y0 + y*p.height, w*p.width, h*p.height]
    # Check both dimensions against the largest physical box, before placement.
    assert image.shape[1] >= 600*rect[2]*fig.get_figwidth()
    assert image.shape[0] >= 600*rect[3]*fig.get_figheight()
    sub = fig.add_axes(rect)
    sub.imshow(image, interpolation='antialiased', aspect='equal')
    sub.axis('off')


def panel(fig, rect, title, color=BLUE):
    ax = fig.add_axes(rect)
    ax.set(xlim=(0, 1), ylim=(0, 1)); ax.axis('off')
    ax.add_patch(Rectangle((0, 0), 1, 1, facecolor='white', edgecolor='#AAB6BA', lw=.55))
    ax.add_patch(Rectangle((0, .90), 1, .10, color=color, linewidth=0))
    ax.text(.5, .95, title, ha='center', va='center', color='white', fontweight='bold', fontsize=6, linespacing=1.4)
    return ax


def txt(ax, x, y, text, **kw):
    ax.text(x, y, text, fontsize=6, ha=kw.pop('ha', 'center'), va='center', linespacing=1.1, **kw)


def main():
    geo = geometria_electrodos(ROOT)
    comp_path = BASE / 'docs/resultados/comparacion_completa.json'
    comp = json.loads(comp_path.read_text())
    selected = indices_geosel(geo, comp)
    centros, dueno, elegidos, det = datos_seleccion(geo)
    assert np.array_equal(np.sort(elegidos), selected[32])
    nsga_path = BASE / 'docs/resultados/nsga2_historia/2obj_s0.json'
    frente = json.loads(nsga_path.read_text())['Control']
    soluciones = soluciones_nsga2(frente)
    d = dataset.datos(ROOT)
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    font = next(f for f in ('Arial', 'Helvetica', 'Liberation Sans', 'Nimbus Sans', 'DejaVu Sans') if f in fonts)
    plt.rcParams.update({'font.family': font, 'font.size': 6, 'pdf.fonttype': 42, 'svg.fonttype': 'none', 'mathtext.fontset': 'stixsans'})
    fig = plt.figure(figsize=(7.16, 3.7), facecolor='white')
    # Extra width is reserved for GeoSel and the one-line inverse equation.
    widths = [.117, .116, .247, .124, .199, .126]
    xs = [.008]
    for w in widths[:-1]:
        xs.append(xs[-1] + w + .011)
    bottom, height = .13, .85
    titles = ['Dataset\nUtah-2002', 'Cross-validation\n(LOGO)', 'Electrode selection',
              'Electrode\nbudgets', 'Inverse reconstruction', 'Evaluation']
    axes = [panel(fig, [x, bottom, w, height], title, GREEN if i == 2 else PURPLE if i == 5 else BLUE)
            for i, (x, w, title) in enumerate(zip(xs, widths, titles))]
    for i in range(5):
        fig.add_artist(FancyArrowPatch((xs[i]+widths[i]+.001, .555), (xs[i+1]-.001, .555),
                                       transform=fig.transFigure, arrowstyle='-|>', mutation_scale=5, lw=.6, color=BLUE))

    ax = axes[0]
    image_in(fig, ax, render_input(d), (.04, .40, .92, .47))
    txt(ax, .5, .32, r'$\mathbf{y}\in\mathbb{R}^{192}$  torso')
    txt(ax, .5, .22, r'$\mathbf{x}\in\mathbb{R}^{599}$  cage')
    txt(ax, .5, .12, r'$\mathbf{A}\in\mathbb{R}^{192\times599}$  BEM')

    ax = axes[1]
    txt(ax, .52, .85, 'Test group', fontweight='bold')
    for col, label in enumerate(('Control', 'I1', 'I2', 'I3')):
        txt(ax, .23+col*.19, .745, label, rotation=90)
    for row in range(4):
        y = .59-row*.112
        txt(ax, .055, y+.045, str(row+1))
        for col in range(4):
            ax.add_patch(Rectangle((.145+col*.19, y), .17, .09, facecolor=BLUE if row == col else PALE,
                                   edgecolor='white', lw=.5))
    txt(ax, .54, .14, 'development')
    txt(ax, .39, .075, 'test')
    ax.add_patch(Rectangle((.09,.13), .06,.035, color=PALE, clip_on=False))
    ax.add_patch(Rectangle((.09,.065), .06,.035, color=BLUE, clip_on=False))
    txt(ax, .5, .025, '× 4 outer folds')

    ax = axes[2]
    txt(ax, .5, .86, 'Signal-independent', fontweight='bold')
    txt(ax, .5, .81, 'Random  ·  Geodesic Voronoi')
    txt(ax, .48, .765, 'D-optimal  ·  ', ha='right')
    txt(ax, .48, .765, 'GeoSel', ha='left', color=GREEN, fontweight='bold')
    ax.add_patch(Rectangle((.025,.475), .95,.255, facecolor='#F4F8F6', edgecolor=GREEN, lw=.5))
    txt(ax, .25, .685, 'Geodesic\npartition\nK = 32', fontweight='bold')
    txt(ax, .74, .685, 'Sequential\nlog-det per cell', fontweight='bold')
    image_in(fig, ax, render_partition(d, geo, centros, elegidos), (.04,.49,.42,.14))
    pos = ax.get_position()
    bars = fig.add_axes([pos.x0+.52*pos.width, pos.y0+.52*pos.height, .42*pos.width, .13*pos.height])
    vals = det['ganancias']; ids = det['candidatos']
    bars.bar(np.arange(len(ids)), vals, color=[GREEN if i == det['elegido'] else '#A5B9B3' for i in ids], width=.8)
    bars.set_ylim(0, max(vals)*1.12); bars.set_xticks([]); bars.set_yticks([])
    for side in ('top','right','left'): bars.spines[side].set_visible(False)
    bars.spines['bottom'].set_linewidth(.5)
    txt(ax, .74, .493, 'candidates')

    ax.add_patch(Rectangle((.025,.025), .95,.425, facecolor='#F1EEF6', edgecolor=PURPLE, lw=.5))
    txt(ax, .5, .427, 'NSGA-II · signal-based baseline', color=PURPLE, fontweight='bold')
    txt(ax, .5, .396, 'uses development-group signals')
    txt(ax, .5, .365, 'fold 1, seed 0')
    txt(ax, .16, .318, 'Encoding', fontweight='bold', color=PURPLE)
    txt(ax, .49, .303, 'Multi-\nobjective\noptimization', fontweight='bold', color=PURPLE)
    txt(ax, .82, .303, 'Budgeted\nselection', fontweight='bold', color=PURPLE)
    image_in(fig, ax, render_encoding(d, soluciones), (.035,.105,.25,.175))
    txt(ax, .16, .067, r'$\mathbf{z}\in$' '\n' r'$\{0,1\}^{192}$')
    plot = fig.add_axes([pos.x0+.355*pos.width, pos.y0+.12*pos.height, .27*pos.width, .13*pos.height])
    plot.scatter([e['K'] for e in frente], [e['re_entrenamiento'] for e in frente],
                 s=3, color=PURPLE, linewidths=0)
    plot.set_xticks([]); plot.set_yticks([])
    for side in ('top', 'right'): plot.spines[side].set_visible(False)
    for side in ('left', 'bottom'): plot.spines[side].set_linewidth(.5)
    txt(ax, .49, .067, 'min RE ·\nmin K')
    for j, k in enumerate(KS):
        txt(ax, .82, .222-j*.047, f'K≤{k}→{soluciones[k]["K"]}')
    txt(ax, .82, .064, 'effective K\nreported')

    ax = axes[3]
    for j, k in enumerate(KS):
        y = .62-j*.235
        image_in(fig, ax, render_budget(d, selected[k]), (.07, y, .86, .175))
        txt(ax, .5, y-.025, f'K = {k}', fontweight='bold')
    txt(ax, .5, .86, 'GeoSel')

    ax = axes[4]
    txt(ax, .5, .79, 'Zero-order Tikhonov', fontweight='bold')
    equation = r'$\hat{\mathbf{x}}_\lambda(S)=\arg\min_{\mathbf{x}}\|\mathbf{A}_S\mathbf{x}-\mathbf{y}_S\|_2^2+\lambda\|\mathbf{x}\|_2^2$'
    txt(ax, .5, .67, equation)
    ax.plot([.07,.93], [.55,.55], color='#AAB6BA', lw=.5)
    txt(ax, .5, .43, 'λ* selection on the 3\ndevelopment groups\n(mean RE)')
    txt(ax, .5, .19, 'Reconstruction of the\nheld-out test group')

    ax = axes[5]
    labels = [('Reconstruction\naccuracy', '(RE, CC, RMSE)'), ('Spatial coverage', '(geodesic distances)'),
              ('Model information', '(log-determinant)'), ('Robustness', '(electrode loss:\nrandom, informative,\ncontiguous)')]
    for j, (title, sub) in enumerate(labels):
        y = .80-j*.20
        ax.text(.06, y, title, ha='left', va='top', fontsize=6, fontweight='bold', color=PURPLE, linespacing=1.2)
        ax.text(.06, y-.014-.043*(title.count('\n')+1), sub, ha='left', va='top', fontsize=6, linespacing=1.2)

    # The full-array reference bypasses electrode selection.
    start = xs[0]+widths[0]/2; end = xs[4]+widths[4]-.008
    fig.lines.append(plt.Line2D([start,start,end,end], [bottom,.045,.045,bottom],
                                transform=fig.transFigure, color=BLUE, lw=.65))
    fig.add_artist(FancyArrowPatch((end,.10), (end,bottom), transform=fig.transFigure,
                                   arrowstyle='-|>', mutation_scale=6, lw=.65, color=BLUE, shrinkA=0, shrinkB=0))
    fig.text((start+end)/2, .045, 'Full array (192)  ·  reference, no selection', ha='center', va='center', fontsize=6,
             bbox=dict(boxstyle='square,pad=.25', facecolor=PALE, edgecolor='#AAB6BA', lw=.5))

    (OUT / 'preview').mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / 'F0_flujo.pdf', dpi=600)
    fig.savefig(OUT / 'F0_flujo.svg', dpi=600)
    fig.savefig(OUT / 'preview/F0_flujo.png', dpi=600)
    plt.close(fig)
    sources = [ROOT / 'Meshes/tank_771_closed.mat', ROOT / 'Meshes/tank_192.mat', ROOT / 'Meshes/cage.mat',
               ROOT / 'Forward_Transforms/BEM_forward_transformation_measured_surface.mat',
               ROOT / 'Interventions/Control/Torso/rsm15may02-ts-0003.mat',
               ROOT / 'Interventions/Control/Cage/rsm15may02-cage-0003.mat', comp_path, nsga_path]
    manifest = OUT / 'manifiesto.json'
    entries = json.loads(manifest.read_text())
    previous = entries.get('F0_flujo')
    entries['F0_flujo'] = {'script': 'tools/figura_flujo.py',
        'fuentes_sha256': {str(p.relative_to(BASE)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        'parametros_y_cifras': {'K': list(KS), 'frame': 163, 'grupo': 'Control', 'run': 3,
            'indices_geosel': {str(k): v.tolist() for k, v in selected.items()},
            'K_particion': 32, 'centros': list(centros), 'dueno': dueno.tolist(),
            'celda': det['celda'], 'candidatos': det['candidatos'].tolist(), 'ganancias': det['ganancias'].tolist(),
            'elegido': det['elegido'], 'png_dpi': 600,
            'nsga2_fold': 'Control', 'nsga2_seed': 0,
            'nsga2_elegidos': {str(k): v for k, v in soluciones.items()},
            'salidas': ['F0_flujo.pdf', 'F0_flujo.svg', 'preview/F0_flujo.png']}}
    if previous != entries['F0_flujo']:
        manifest.write_text(json.dumps(entries, ensure_ascii=False, indent=2) + '\n')


if __name__ == '__main__':
    main()
