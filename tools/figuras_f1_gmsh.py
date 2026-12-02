"""Figura F1: potencial observado y reconstrucciones sobre la jaula."""
import os
from pathlib import Path
import tempfile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat

from . import figuras_paper_v2 as f
from .utah2002_tikhonov import _factor, _reconstruir, metricas
from .utah2002_runs import load_run


def datos_f1(comp, geo):
    entries = comp['resultados']
    def entry(m, k):
        return next(e for e in entries if e['metodo'] == m and e['K'] == k and e['prueba'] == 'Control' and e['seed'] == 0)
    h, full = entry('hibrido', 32), entry('completo', 192)
    d = load_run(f.ROOT, 'Control', 3)
    x, y = d['cage'], d['torso']
    s = np.array(h['indices'])
    rh = _reconstruir(_factor(geo['A'][s]), y[s], h['principal']['lambda'])
    rf = _reconstruir(_factor(geo['A']), y, full['principal']['lambda'])
    norms = np.linalg.norm(x, axis=0)
    errors = np.divide(np.linalg.norm(rf-x, axis=0), norms, out=np.full_like(norms, np.nan), where=norms > 0)
    frame = int(np.nanargmin(abs(errors-np.nanmedian(errors))))
    return x, rh, rf, frame, d


def main():
    import gmsh
    comp = f.read_json('docs/resultados/comparacion_completa.json')
    geo = f.protocolo.geometria_electrodos(f.ROOT)
    x, rh, rf, frame, d = datos_f1(comp, geo)
    cage = loadmat(f.ROOT/'Meshes/cage.mat', squeeze_me=True, struct_as_record=False)['cage']
    vertices = np.asarray(cage.node).T
    faces = np.asarray(cage.face).T.astype(int)
    arrays = [a[:, frame] for a in (x, rh, rf)]
    limit = max(np.max(abs(a)) for a in arrays)
    f.OUT.mkdir(parents=True, exist_ok=True)
    (f.OUT/'preview').mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(6.5, 3.5))
    try:
        gmsh.initialize(['', '-nopopup'])
        gmsh.option.setNumber('General.Terminal', 0)
        gmsh.model.add('cage')
        gmsh.model.addDiscreteEntity(2, 1)
        gmsh.model.mesh.addNodes(2, 1, list(range(1, len(vertices)+1)), vertices.ravel().tolist())
        gmsh.model.mesh.addElementsByType(1, 2, list(range(1, len(faces)+1)), faces.ravel().tolist())
        gmsh.fltk.initialize()  # shortcut: debe ir DESPUÉS de construir la malla; antes el render sale en blanco (verificado)
        gmsh.option.setNumber('Mesh.SurfaceFaces', 0)
        gmsh.option.setNumber('General.Axes', 0)
        gmsh.option.setNumber('General.SmallAxes', 0)
        gmsh.option.setNumber('General.Color.Background', 0xFFFFFFFF)
        gmsh.option.setNumber('General.Color.Foreground', 0x000000FF)
        gmsh.option.setNumber('General.RotationX', -65)
        gmsh.option.setNumber('General.RotationY', 0)
        gmsh.option.setNumber('General.RotationZ', -65)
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
                axes[i].imshow(plt.imread(path))
                gmsh.view.remove(tag)
        backend = 'gmsh'
    except Exception as exc:
        print('gmsh falló; usando matplotlib:', exc)
        for ax in axes: ax.remove()
        axes = [fig.add_subplot(1,3,i+1, projection='3d') for i in range(3)]
        for ax, values in zip(axes, arrays):
            surf = ax.plot_trisurf(*vertices.T, triangles=faces-1, linewidth=0, shade=False)
            surf.set_facecolors(plt.cm.coolwarm(plt.Normalize(-limit,limit)(values[faces-1].mean(axis=1))))
            ax.view_init(15,163); ax.set_box_aspect(np.ptp(vertices,axis=0))
        backend = 'matplotlib'
    finally:
        if gmsh.isInitialized(): gmsh.finalize()
    for ax, title in zip(axes, ['a  Real', 'b  GeoSel · 32', 'c  Completo · 192']):
        ax.set_axis_off(); ax.set_title(title)
    fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(-limit,limit), cmap='coolwarm'), ax=axes, orientation='horizontal', fraction=.035, pad=.01)
    fig.subplots_adjust(left=.02,right=.98,top=.9,bottom=.2,wspace=.03)
    f.save(fig,'F1_motivacion')
    print('F1:', backend, 'frame', frame, 'RE GeoSel', metricas(rh[:,frame:frame+1],x[:,frame:frame+1])['re'], 'RE completo', metricas(rf[:,frame:frame+1],x[:,frame:frame+1])['re'])

if __name__ == '__main__': main()
