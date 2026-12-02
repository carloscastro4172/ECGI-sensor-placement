"""Figuras de geometría: paneles renderizados con gmsh (xvfb-run -a si no hay pantalla); composición y tabla con matplotlib."""
import csv
import json
from pathlib import Path
import numpy as np
import gmsh
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .geometria_electrodos import OUT, ROOT
from .correr_tikhonov_ponderado import distancias_a_vertices, malla_torso
from .utah2002_io import load_geometria
from .utah2002_protocolo import geometria_electrodos


def calidad(V, F):
    gmsh.clear()
    gmsh.model.add('superficie')
    gmsh.model.addDiscreteEntity(2, 1)
    gmsh.model.mesh.addNodes(2, 1, np.arange(1, len(V) + 1), V.ravel())
    tags = np.arange(1, len(F) + 1)
    gmsh.model.mesh.addElementsByType(1, 2, tags, (F + 1).ravel())
    return np.asarray(gmsh.model.mesh.getElementQualities(tags, 'gamma'))


def render(V, F, vals, out, puntos=None, lado=800):
    """Panel con gmsh en un proceso aparte: malla visible, color por cara (vals en [0,1]) y electrodos como esferas."""
    import subprocess, tempfile
    with tempfile.TemporaryDirectory() as tmp:
        npz = Path(tmp) / 'panel.npz'
        np.savez(npz, V=V, F=F, vals=np.asarray(vals, dtype=float), tiene_puntos=puntos is not None,
                 puntos=np.asarray(puntos if puntos is not None else np.zeros((0, 3))))
        subprocess.run(['uv', 'run', '--with', 'gmsh', '--with', 'numpy', 'python', str(Path(__file__).with_name('render_gmsh_panel.py')), str(npz), str(out)], check=True)


def guardar(fig, name):
    fig.savefig(OUT / (name + '.png'), dpi=180, bbox_inches='tight')
    fig.savefig(OUT / (name + '.pdf'), bbox_inches='tight')
    plt.close(fig)


def recortar(png, margen=12):
    """Quita el margen blanco del panel para que la malla ocupe casi todo el cuadro."""
    img = plt.imread(png)
    filas, cols = np.where((img[..., :3] < 0.97).any(-1))
    return img[max(filas.min() - margen, 0):filas.max() + margen, max(cols.min() - margen, 0):cols.max() + margen]


def componer(paneles, titulos, filas, columnas, titulo, nombre):
    fig, axs = plt.subplots(filas, columnas, figsize=(4 * columnas, 4.2 * filas), squeeze=False)
    for ax, png, t in zip(axs.ravel(), paneles, titulos):
        ax.imshow(recortar(png)); ax.set_title(t); ax.axis('off')
    for ax in axs.ravel()[len(paneles):]:
        ax.axis('off')
    fig.suptitle(titulo)
    guardar(fig, nombre)


def main():
    gmsh.initialize(['', '-nopopup'])
    gmsh.option.setNumber('General.Terminal', 0)
    try:
        _figuras()
    finally:
        gmsh.finalize()


def _figuras():
    V, F = malla_torso(ROOT)
    geo = geometria_electrodos(ROOT)
    cage = load_geometria(ROOT)['cage']
    C, CF = np.asarray(cage['node']).T, np.asarray(cage['face']).T.astype(int) - 1
    dv = distancias_a_vertices(V, F, geo['idx'])
    entradas = json.loads((OUT / 'manifiesto.json').read_text())['subconjuntos']
    resumen = {}
    # F1: construcción y mallado. Color = calidad gamma de cada triángulo.
    paneles, titulos = [], []
    for nombre, v, f, con_puntos in (('Torso', V, F, True), ('Jaula', C, CF, False)):
        q = calidad(v, f)
        resumen[nombre.lower()] = {'metrica': 'gamma (gmsh)', 'minimo': float(q.min()), 'media': float(q.mean()),
                                   'triangulos': len(f), 'nodos': len(v), 'calculado_con': 'gmsh ' + gmsh.__version__ if hasattr(gmsh, '__version__') else 'gmsh'}
        png = OUT / f'_panel_F1_{nombre.lower()}.png'
        render(v, f, q, png, V[geo['idx']] if con_puntos else None)
        paneles.append(png); titulos.append(f'{nombre} · {len(f)} triángulos, {len(v)} nodos')
    componer(paneles, titulos, 1, 2, 'Construcción y mallado (gmsh). Color: calidad gamma por triángulo; puntos: electrodos del tanque.', 'F1_mallas')
    (OUT / 'calidad_mallas.json').write_text(json.dumps(resumen, indent=2, ensure_ascii=False) + '\n')

    def buscar(m, fold='geom', seed=0):
        return np.array(next(e['indices'] for e in entradas if e['metodo'] == m and e['K'] == 32 and e['pliegue'] == fold and e['semilla'] == seed))

    def panel_seleccion(S, nombre):
        owner = np.argmin(dv[S], axis=0)
        # Cada cara toma la celda de su primer vértice. Un orden aleatorio fijo de colores hace que celdas vecinas se distingan.
        orden = np.random.default_rng(0).permutation(len(S))
        vals = orden[owner][F[:, 0]] / max(len(S) - 1, 1)
        png = OUT / f'_panel_{nombre}.png'
        render(V, F, vals, png, V[geo['idx'][S]])
        return png

    # F2: celdas de Voronoi geodésicas con K=32, un panel por selector.
    metodos = ('aleatorio', 'voronoi', 'dopt', 'hibrido')
    paneles = [panel_seleccion(buscar(m), f'F2_{m}') for m in metodos]
    componer(paneles, list(metodos), 1, 4, 'Celdas de Voronoi geodésicas con K=32 (gmsh). Color: celda de cada electrodo; puntos: electrodos seleccionados.', 'F2_voronoi')

    # F3: híbrido (fila superior) frente a NSGA-II (fila inferior) por pliegue, K=32, semilla 0.
    folds = ('Control', 'I1', 'I2', 'I3')
    # F3: fila superior, selectores sin datos (no dependen del pliegue); fila inferior, NSGA-II por pliegue de prueba.
    paneles, titulos = [], []
    for m, t in (('aleatorio', 'Aleatorio (semilla 0)'), ('voronoi', 'Voronoi'), ('dopt', 'D-óptimo'), ('hibrido', 'Híbrido')):
        paneles.append(panel_seleccion(buscar(m), f'F3_{m}')); titulos.append(t)
    for nombre in folds:
        paneles.append(panel_seleccion(buscar('nsga2', nombre), f'F3_nsga2_{nombre}')); titulos.append('NSGA-II · ' + nombre)
    componer(paneles, titulos, 2, 4, 'Selectores sin datos (fila superior) frente a NSGA-II por pliegue (fila inferior), K=32, gmsh. Puntos negros: electrodos seleccionados.', 'F3_nsga2_frente_a_todos')

    # F4: tabla de métricas (matplotlib). Las métricas vienen de metricas.csv, sin cambios.
    with (OUT / 'metricas.csv').open() as f:
        rows = list(csv.DictReader(f))
    cols = ['cobertura_media', 'fill_distance', 'separacion_minima', 'vecino_medio', 'cv_voronoi', 'fidelidad_distancias', 'volumen_relativo']
    fig, axes = plt.subplots(3, 1, figsize=(14, 11))
    for ax, k in zip(axes, (16, 32, 64)):
        r = [x for x in rows if int(x['K']) == k]
        labels = [x['metodo'] + (' ' + x['pliegue'] if x['metodo'] == 'nsga2' else '') for x in r]
        table = ax.table(cellText=[[f"{float(x[c]):.3f}" for c in cols] for x in r], rowLabels=labels,
                         colLabels=['Cob. media', 'Fill', 'Separación', 'Vecino', 'CV áreas', 'W1 / media', 'Volumen'], loc='center', cellLoc='center')
        table.auto_set_font_size(False); table.set_fontsize(9); table.scale(1, 1.25)
        ax.set_title(f'K = {k} · aleatorio: media de 20 semillas'); ax.axis('off')
    fig.tight_layout(); guardar(fig, 'F4_metricas')


if __name__ == '__main__':
    main()
