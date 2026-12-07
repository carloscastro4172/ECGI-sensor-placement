"""Figura F1: potencial observado y reconstrucciones de los cinco selectores (K=32) y del arreglo completo.

Frame representativo (regla independiente de cualquier método): el frame cuyo RE medio entre las
seis reconstrucciones está más cerca de la mediana de ese mismo valor sobre todos los frames del registro.
"""
import json
from pathlib import Path
import tempfile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat

from . import figuras_paper_v2 as f
from .utah2002_tikhonov import _factor, _reconstruir
from .utah2002_runs import load_run

f.OUT = f.BASE / 'docs/paper/figuras'
METODOS = [('aleatorio', 'b  Random · 32'), ('voronoi', 'c  Voronoi · 32'), ('dopt', 'd  D-optimal · 32'),
           ('hibrido', 'e  GeoSel · 32'), ('nsga2', 'f  NSGA-II · ≤32'), ('completo', 'g  Full array · 192')]


def error_relativo_por_frame(x, v):
    normas = np.linalg.norm(x, axis=0)
    return np.divide(np.linalg.norm(v - x, axis=0), normas, out=np.full_like(normas, np.nan), where=normas > 0)


def reconstrucciones(comp, geo, prueba='Control', run=3, seed=0, K=32, semilla_nsga=0):
    """Reconstrucciones del mismo registro con cada selección registrada (seed 0 para aleatorio y NSGA-II)."""
    def entrada(m, k):
        return next(e for e in comp['resultados'] if e['metodo'] == m and e['K'] == k and e['prueba'] == prueba and e['seed'] == seed)
    d = load_run(f.ROOT, prueba, run)
    x, y = d['cage'], d['torso']
    recs = {}
    for m in ('aleatorio', 'voronoi', 'dopt', 'hibrido'):
        e = entrada(m, K)
        S = np.array(e['indices'])
        recs[m] = _reconstruir(_factor(geo['A'][S]), y[S], e['principal']['lambda'])
    e = entrada('completo', 192)
    recs['completo'] = _reconstruir(_factor(geo['A']), y, e['principal']['lambda'])
    # NSGA-II: mismo criterio que E1 (menor RE de entrenamiento entre individuos con K <= K)
    frente = json.loads((f.BASE / f'docs/resultados/nsga2_historia/2obj_s{semilla_nsga}.json').read_text())[prueba]
    c = min((r for r in frente if r['K'] <= K), key=lambda r: r['re_entrenamiento'])
    S = np.array(c['indices'])
    recs['nsga2'] = _reconstruir(_factor(geo['A'][S]), y[S], float(c['lambda']))
    return x, recs


def datos_f1(comp, geo):
    x, recs = reconstrucciones(comp, geo)
    medio = np.mean([error_relativo_por_frame(x, recs[m]) for m, _ in METODOS], axis=0)
    frame = int(np.nanargmin(np.abs(medio - np.nanmedian(medio))))
    return x, recs, frame


def render_gmsh(vertices, faces, arrays, limit):
    import gmsh
    try:
        gmsh.initialize(['', '-nopopup'])
        gmsh.option.setNumber('General.Terminal', 0)
        gmsh.model.add('cage')
        gmsh.model.addDiscreteEntity(2, 1)
        gmsh.model.mesh.addNodes(2, 1, list(range(1, len(vertices)+1)), vertices.ravel().tolist())
        gmsh.model.mesh.addElementsByType(1, 2, list(range(1, len(faces)+1)), faces.ravel().tolist())
        gmsh.fltk.initialize()  # shortcut: debe ir DESPUÉS de construir la malla; antes el render sale en blanco (verificado)
        gmsh.option.setNumber('Mesh.SurfaceFaces', 0)
        gmsh.option.setNumber('Mesh.SurfaceEdges', 0)
        gmsh.option.setNumber('General.Axes', 0)
        gmsh.option.setNumber('General.SmallAxes', 0)
        gmsh.option.setNumber('General.Color.Background', 0xFFFFFFFF)
        gmsh.option.setNumber('General.Color.Foreground', 0x000000FF)
        gmsh.option.setNumber('General.RotationX', -65)
        gmsh.option.setNumber('General.RotationY', 0)
        gmsh.option.setNumber('General.RotationZ', -65)
        imagenes = []
        with tempfile.TemporaryDirectory() as tmp:
            for i, values in enumerate(arrays):
                tag = gmsh.view.add('potential')
                gmsh.view.addModelData(tag, 0, 'cage', 'NodeData', list(range(1,len(vertices)+1)), [[float(v)] for v in values])
                gmsh.view.option.setNumber(tag, 'RangeType', 2)
                gmsh.view.option.setNumber(tag, 'CustomMin', -limit)
                gmsh.view.option.setNumber(tag, 'CustomMax', limit)
                gmsh.view.option.setNumber(tag, 'ShowScale', 0)
                gmsh.view.option.setNumber(tag, 'IntervalsType', 3)
                gmsh.view.option.setNumber(tag, 'ColormapNumber', 10)
                gmsh.fltk.update()
                gmsh.fltk.wait(0.5)
                path = str(Path(tmp)/f'{i}.png')
                gmsh.write(path)
                imagenes.append(plt.imread(path))
                gmsh.view.remove(tag)
        return imagenes
    finally:
        if gmsh.isInitialized(): gmsh.finalize()


def main():
    comp = f.read_json('docs/resultados/comparacion_completa.json')
    geo = f.protocolo.geometria_electrodos(f.ROOT)
    x, recs, frame = datos_f1(comp, geo)
    cage = loadmat(f.ROOT/'Meshes/cage.mat', squeeze_me=True, struct_as_record=False)['cage']
    vertices = np.asarray(cage.node).T
    faces = np.asarray(cage.face).T.astype(int)
    arrays = [x[:, frame]] + [recs[m][:, frame] for m, _ in METODOS]
    limit = max(np.max(abs(a)) for a in arrays)
    f.OUT.mkdir(parents=True, exist_ok=True)
    (f.OUT/'preview').mkdir(exist_ok=True)
    fig, axes = plt.subplots(2, 4, figsize=(9.5, 6.0))
    axes = axes.ravel()
    try:
        imagenes = render_gmsh(vertices, faces, arrays, limit)
        for i, img in enumerate(imagenes):
            axes[i].imshow(img)
        backend = 'gmsh'
    except Exception as exc:
        print('gmsh falló; usando matplotlib:', exc)
        for ax in axes[:7]: ax.remove()
        axes = list(axes)
        for i, values in enumerate(arrays):
            ax = fig.add_subplot(2, 4, i+1, projection='3d')
            surf = ax.plot_trisurf(*vertices.T, triangles=faces-1, linewidth=0, shade=False)
            surf.set_facecolors(plt.cm.coolwarm(plt.Normalize(-limit,limit)(values[faces-1].mean(axis=1))))
            ax.view_init(15,163); ax.set_box_aspect(np.ptp(vertices,axis=0))
            axes[i] = ax
        backend = 'matplotlib'
    titulos = ['a  Observed'] + [t for _, t in METODOS]
    for ax, title in zip(axes[:7], titulos):
        ax.set_axis_off(); ax.set_title(title, fontsize=8)
    # Panel h: RE en el frame frente a la mediana de la misma run (todos los frames).
    ax = axes[7]
    nombres = ['Random', 'Voronoi', 'D-optimal', 'GeoSel', 'NSGA-II', 'Full array']
    en_frame = [error_relativo_por_frame(x, recs[m])[frame] for m, _ in METODOS]
    mediana = [np.nanmedian(error_relativo_por_frame(x, recs[m])) for m, _ in METODOS]
    pos = np.arange(len(METODOS))
    colores = [f.COLORS[m] for m, _ in METODOS]
    ax.barh(pos + .2, en_frame, height=.4, color=colores)
    ax.barh(pos - .2, mediana, height=.4, color=colores, alpha=.35)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color='0.3', label='shown frame'),
                       plt.Rectangle((0, 0), 1, 1, color='0.3', alpha=.35, label='recording median')], fontsize=6)
    ax.set_yticks(pos, nombres, fontsize=7); ax.invert_yaxis()
    ax.set(xlabel='RE (dark: frame; light: median)', title='h  Frame and recording RE', xlim=(0, max(max(en_frame), max(mediana)) * 1.15))
    ax.tick_params(axis='x', labelsize=7)
    cax = fig.add_axes([.08, .08, .55, .02])
    fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(-limit,limit), cmap='coolwarm'), cax=cax, orientation='horizontal', label='Potential (mV)')
    fig.subplots_adjust(left=.02, right=.98, top=.94, bottom=.17, wspace=.12, hspace=.3)
    f.save(fig, 'F1_motivacion')
    print('F1:', backend, 'frame', frame, {m: round(float(error_relativo_por_frame(x, recs[m])[frame]), 4) for m, _ in METODOS})


if __name__ == '__main__':
    main()
