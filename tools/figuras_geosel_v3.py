"""Figuras GeoSel y calibración a partir de los resultados registrados."""
import hashlib
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from scipy.io import loadmat
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

from . import seleccion_electrodos as se
from .utah2002_protocolo import geometria_electrodos
from .correr_tikhonov_ponderado import malla_torso

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / 'docs/paper_v3/figuras'
ROOT = Path(os.environ.get('UTAH2002_DIR', BASE / 'Dataset/Utah-2002-05-15')).resolve()
plt.rcParams.update({'font.size': 8, 'pdf.fonttype': 42})


def detalle_celda(geo, k=32):
    A = geo['A']
    centros, dueno = se.asignacion_voronoi(geo['D'], k)
    cantidades = np.bincount(dueno, minlength=k)
    celda = min(np.flatnonzero(cantidades == cantidades.max()), key=lambda t: centros[t])
    M = geo['lambda0'] * np.eye(A.shape[1])
    elegidos = []
    for t in range(k):
        candidatos = np.flatnonzero(dueno == t)
        ganancias = se._ganancias_dopt(M, A[candidatos])
        elegido = int(candidatos[np.argmax(ganancias)])
        if t == celda:
            detalle = dict(celda=int(celda), centro=int(centros[t]), candidatos=candidatos,
                           ganancias=ganancias, elegido=elegido, anteriores=elegidos.copy())
        elegidos.append(elegido)
        M += np.outer(A[elegido], A[elegido])
    assert np.array_equal(np.sort(elegidos), se.hibrido(A, k, geo['D'], seed=0, lambda0=geo['lambda0']))
    return centros, dueno, np.array(elegidos), detalle


def guardar(fig, nombre):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'preview').mkdir(exist_ok=True)
    fig.savefig(OUT / (nombre + '.pdf'), bbox_inches='tight')
    fig.savefig(OUT / 'preview' / (nombre + '.png'), dpi=180, bbox_inches='tight')
    plt.close(fig)


def figura_geosel(geo):
    v, faces = malla_torso(ROOT)
    cage = loadmat(ROOT / 'Meshes/cage.mat', squeeze_me=True, struct_as_record=False)['cage']
    cv, cf = np.asarray(cage.node).T, np.asarray(cage.face).T.astype(int) - 1
    centros, dueno, elegidos, det = detalle_celda(geo)
    edges = np.vstack((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    w = np.linalg.norm(v[edges[:, 0]] - v[edges[:, 1]], axis=1)
    graph = coo_matrix((np.r_[w, w], (np.r_[edges[:, 0], edges[:, 1]], np.r_[edges[:, 1], edges[:, 0]])), shape=(len(v), len(v))).tocsr()
    propietario = np.argmin(dijkstra(graph, directed=False, indices=geo['idx'][centros]), axis=0)
    faces_owner = np.array([np.bincount(propietario[f], minlength=32).argmax() for f in faces])
    pts = v[geo['idx']]
    fig = plt.figure(figsize=(10, 3.8))
    for i, title in enumerate(('a  Candidatos', 'b  Voronoi geodésico', 'c  GeoSel (32)')):
        ax = fig.add_subplot(1, 4, i + 1, projection='3d')
        if i == 1:
            surf = ax.plot_trisurf(*v.T, triangles=faces, linewidth=0, shade=False, alpha=.8)
            surf.set_facecolors(plt.get_cmap('tab20')(faces_owner % 20))
        else:
            ax.plot_trisurf(*v.T, triangles=faces, color='#d5e4e9', linewidth=.1, edgecolor='#b8c8cd', alpha=.12, shade=False)
            if i == 0:
                ax.scatter(*pts.T, s=7, color='#144f70', depthshade=False)
            else:
                ax.plot_trisurf(*v.T, triangles=faces[faces_owner == det['celda']], color='#e07b24', linewidth=0, alpha=.9, shade=False)
                ax.scatter(*pts.T, s=5, color='#9aa7ac', depthshade=False)
                ax.scatter(*pts[det['candidatos']].T, s=16, color='#d9641e', depthshade=False)
                ax.scatter(*pts[elegidos].T, s=28, color='#144f70', depthshade=False)
        ax.view_init(20, -65)
        ax.set_box_aspect(np.ptp(v, axis=0))
        ax.set_axis_off()
        ax.set_title(title, loc='left')
    ax = fig.add_subplot(1, 4, 4)
    ids, g = det['candidatos'], det['ganancias']
    colors = ['#bb513c' if x == det['elegido'] else '#37778d' for x in ids]
    ax.bar(np.arange(len(ids)), g, color=colors)
    ax.set_xticks(np.arange(len(ids)), ids, rotation=90)
    ax.set(xlabel='Índice de electrodo', ylabel='Ganancia D-óptima', title='d  Candidatos de una celda')
    fig.text(.5, .04, 'c: naranja, candidatos de la celda de (d); azul, los 32 elegidos. d: rojo, electrodo elegido (máxima ganancia).\nGanancia = log(1 + aᵀ M⁻¹ a), con M acumulada hasta esa celda. Celda: la de más candidatos (empate: menor índice de centro).', ha='center', fontsize=7.5)
    fig.subplots_adjust(left=.02, right=.98, top=.87, bottom=.30, wspace=.23)
    guardar(fig, 'F2_geosel')
    return dict(K=32, semilla=0, regla_celda='mayor número de candidatos; empate por menor índice de centro', celda=det['celda'], centro=det['centro'], candidatos=ids.tolist(), elegido=det['elegido'], ganancia_elegida=float(g[np.argmax(g)]), indices_hibrido=sorted(elegidos.tolist()), lambda0=geo['lambda0'])


def figura_calibracion(d):
    p = d['prueba_externa']
    assert (p['grupo'], p['K'], p['semilla']) == ('I1', 32, 0)
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.8))
    levels = ('50', '90', '95')
    x = np.array([50, 90, 95])
    colores = {'aleatorio': '#59656b', 'voronoi': '#b46718', 'dopt': '#398054', 'hibrido': '#1764a0'}
    nombres = {'aleatorio': 'Aleatorio', 'voronoi': 'Voronoi', 'dopt': 'D-óptimo', 'hibrido': 'GeoSel'}
    estilos = {'gaussiano': ('-', 'o'), 'escala': ('--', 's'), 'conformal': (':', '^')}
    for metodo, color in colores.items():
        for intervalo, (linea, marca) in estilos.items():
            vals = [p['agregados'][metodo][n][intervalo]['corregido']['media_runs'] for n in levels]
            cov = np.array([v['cobertura'] * 100 for v in vals])
            ci = np.array([d['bootstrap']['ic95_percentil'][metodo][n][intervalo]['cobertura'] for n in levels]) * 100
            axes[0].errorbar(x, cov, yerr=[cov-ci[:, 0], ci[:, 1]-cov], color=color, ls=linea, marker=marca, ms=3, lw=.8, capsize=1)
            axes[1].plot(x, [v['is'] for v in vals], color=color, ls=linea, marker=marca, ms=3, lw=.8)
    axes[0].plot([50, 100], [50, 100], color='black', lw=.7, ls='--')
    axes[0].fill_between([45, 100], [40, 95], [50, 105], color='#dddddd', alpha=.5, lw=0, label='regla ±5 puntos')
    axes[0].set(title='a  Cobertura', xlabel='Cobertura nominal (%)', ylabel='Cobertura empírica (%)', xticks=x)
    axes[1].set(title='b  Puntuación de intervalo', xlabel='Cobertura nominal (%)', ylabel='Interval score', xticks=x)
    handles = [plt.Line2D([], [], color=c, label=nombres[m]) for m, c in colores.items()]
    handles += [plt.Line2D([], [], color='black', ls=ls, marker=mk, label=n.capitalize()) for n, (ls, mk) in estilos.items()]
    handles.append(Patch(color='#dddddd', label='banda de la regla (±0,05)'))
    fig.legend(handles=handles, loc='lower center', ncol=3, frameon=False, fontsize=7)
    fig.subplots_adjust(left=.1, right=.98, top=.88, bottom=.3, wspace=.34)
    guardar(fig, 'F6_calibracion_compacta')
    return {'grupo':'I1', 'K':32, 'semilla':0, 'niveles':[50,90,95], 'estimador':'media_runs', 'intervalos':'IC95 bootstrap por run'}


def main():
    geo = geometria_electrodos(ROOT)
    comp = json.loads((BASE / 'docs/resultados/comparacion_completa.json').read_text())
    f2 = figura_geosel(geo)
    ref = next(x for x in comp['resultados'] if x['metodo'] == 'hibrido' and x['K'] == 32 and x['seed'] == 0)
    assert f2['indices_hibrido'] == ref['indices']
    e3 = BASE / 'docs/resultados/revision/e3_calibracion.json'
    f6 = figura_calibracion(json.loads(e3.read_text()))
    manifest = OUT / 'manifiesto.json'
    data = json.loads(manifest.read_text()) if manifest.exists() else {}
    def entry(params, paths):
        return {'script':'tools/figuras_geosel_v3.py', 'fuentes_sha256':{str(p.relative_to(BASE)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}, 'parametros_y_cifras':params}
    sources = [ROOT / 'Meshes/tank_771_closed.mat', ROOT / 'Meshes/tank_192.mat', ROOT / 'Meshes/cage.mat', ROOT / 'Forward_Transforms/BEM_forward_transformation_measured_surface.mat', BASE / 'docs/resultados/comparacion_completa.json']
    data['F2_geosel'] = entry(f2, sources)
    data['F6_calibracion_compacta'] = entry(f6, [e3])
    manifest.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(f2, ensure_ascii=False))


if __name__ == '__main__':
    main()
