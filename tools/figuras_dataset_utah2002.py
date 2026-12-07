"""Figuras del dataset Utah-2002 (sección Datasets): geometrías y potenciales medidos de Control, run 3.

Uso: ~/.venvs/ecgi/bin/python -m tools.figuras_dataset_utah2002
Salida: docs/paper/figuras/dataset/*.png (450 DPI, fondo blanco y transparente) y entrada en manifiesto.json.

Solo visualiza datos medidos: no reconstruye, no selecciona electrodos y no modifica las señales.
Unidades: coordenadas en mm (Docs/report.pdf, sección 7), potenciales en mV (campo `unit` de los .mat).
La orientación anatómica no está documentada en el dataset: las vistas se nombran por eje (+y, −y).

Frames:
  - 502: frame de las comparaciones experimentales (figura F1 del manuscrito).
  - descriptivo: argmax_t min(σ_cage(t)/max σ_cage, σ_torso(t)/max σ_torso), con σ la desviación
    estándar espacial de los potenciales en cada instante. Elige el instante en que ambos mapas tienen
    a la vez la mayor dispersión espacial relativa; no depende de ningún método.
"""
import hashlib
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from scipy.io import loadmat
from scipy.spatial import cKDTree

from .correr_tikhonov_ponderado import malla_torso
from .utah2002_io import load_geometria
from .utah2002_runs import load_run

BASE = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get('UTAH2002_DIR', BASE / 'Dataset/Utah-2002-05-15')).resolve()
OUT = BASE / 'docs/paper/figuras/dataset'
GRUPO, RUN, FRAME_EXPERIMENTAL = 'Control', 3, 502
DPI = 450
CMAP = 'RdBu_r'
CMAP_CAGE = 'coolwarm'
GRIS_TORSO, GRIS_NODO, GRIS_SILUETA = '#b4b9be', '#8c939a', '#7d848b'
VISTAS = {'ymas': (0, 1, 0), 'ymenos': (0, -1, 0)}
OBLICUA = (0.75, 1.0, 0.42)
MATERIAL = dict(ambient=0.22, diffuse=0.78, specular=0.18, specular_power=24)
R_ELECTRODO, R_NODO, R_CAGE = 3.6, 1.1, 0.9  # mm


def frame_descriptivo(X, Y):
    """Instante de mayor dispersión espacial conjunta (ver docstring del módulo). Devuelve (frame, puntuaciones)."""
    sx, sy = X.std(axis=0), Y.std(axis=0)
    s = np.minimum(sx / sx.max(), sy / sy.max())
    f = int(np.argmax(s))
    return f, {'puntuacion': float(s[f]), 'sigma_cage_rel': float(sx[f] / sx.max()),
               'sigma_torso_rel': float(sy[f] / sy.max()), 'top5': np.argsort(-s)[:5].tolist(),
               'puntuacion_f502': float(s[FRAME_EXPERIMENTAL])}


def _poly(V, F):
    return pv.PolyData(np.asarray(V, float), np.c_[np.full(len(F), 3), np.asarray(F, int)].ravel())


def _escala(v):
    """Límite simétrico: máximo |v| redondeado hacia arriba a 0,1 mV (0,01 mV si es menor que 0,1)."""
    paso = 0.1 if np.abs(v).max() >= 0.1 else 0.01
    return float(np.ceil(np.abs(v).max() / paso - 1e-9) * paso)


def datos(root=ROOT):
    """Carga y verifica geometrías y señales del registro. Falla si algo no corresponde."""
    g = load_geometria(root)
    Vt, Ft = malla_torso(root)
    cage_V, cage_F = np.asarray(g['cage']['node'], float).T, np.asarray(g['cage']['face'], int).T - 1
    el = np.asarray(g['tank_192']['pts'], float).T
    run = load_run(root, GRUPO, RUN)
    assert cage_V.shape == (599, 3) and el.shape == (192, 3) and Vt.shape == (771, 3)
    assert cage_F.min() == 0 and cage_F.max() == 598 and Ft.min() == 0 and Ft.max() == 770
    assert FRAME_EXPERIMENTAL < run['numframes']
    unidades = {k: str(loadmat(run[f'path_{k}'], squeeze_me=True, struct_as_record=False)['ts'].unit) for k in ('torso', 'cage')}
    assert unidades == {'torso': 'mV', 'cage': 'mV'}, unidades
    dist, idx = cKDTree(Vt).query(el)
    assert dist.max() == 0 and len(np.unique(idx)) == 192, 'los electrodos no coinciden con nodos de la malla cerrada'
    # el cage debe quedar dentro del torso (misma referencia espacial que la matriz BEM)
    assert np.all(cage_V.min(0) > Vt.min(0)) and np.all(cage_V.max(0) < Vt.max(0))
    assert np.isfinite(run['cage']).all() and np.isfinite(run['torso']).all()
    return dict(torso_V=Vt, torso_F=Ft, idx_el=idx, cage_V=cage_V, cage_F=cage_F, el=el,
                X=run['cage'], Y=run['torso'], etiqueta=str(run['label']), frames=int(run['numframes']))


# ---------------------------------------------------------------- render 3D

def _plotter(size):
    p = pv.Plotter(off_screen=True, window_size=size, image_scale=2, lighting='none')
    p.set_background('white')
    p.enable_depth_peeling(number_of_peels=16, occlusion_ratio=0.0)
    p.enable_parallel_projection()
    p.enable_anti_aliasing('ssaa')
    # luz principal, de relleno y de contorno, fijas respecto a la cámara
    for pos, intensidad in (((0.6, 0.9, 1.0), 0.75), ((-0.9, -0.3, 0.8), 0.35), ((0.0, 0.4, -1.0), 0.30)):
        p.add_light(pv.Light(position=pos, focal_point=(0, 0, 0), intensity=intensidad, light_type='camera light'))
    return p


def _torso(p, d, opacidad):
    torso = _poly(d['torso_V'], d['torso_F'])
    p.add_mesh(torso, color=GRIS_TORSO, opacity=opacidad, smooth_shading=True, **MATERIAL)
    p.add_silhouette(torso, color=GRIS_SILUETA, line_width=1.3, opacity=0.8)


def _esferas(p, pts, r, valores=None, vlim=None, color=None):
    esf = pv.Sphere(radius=r, theta_resolution=20, phi_resolution=20)
    nube = pv.PolyData(np.asarray(pts, float))
    if valores is None:
        p.add_mesh(nube.glyph(geom=esf, scale=False, orient=False), color=color, smooth_shading=True, **MATERIAL)
        return
    nube['v'] = np.asarray(valores, float)
    p.add_mesh(nube.glyph(geom=esf, scale=False, orient=False), scalars='v', cmap=CMAP, clim=(-vlim, vlim),
               smooth_shading=True, show_scalar_bar=False, **MATERIAL)


def _cage(p, d, x, vlim, marcar_electrodos=False):
    p.add_mesh(_poly(d['cage_V'], d['cage_F']), scalars=np.asarray(x, float), cmap=CMAP_CAGE, clim=(-vlim, vlim),
               smooth_shading=True, show_scalar_bar=False, interpolate_before_map=True, **MATERIAL)
    if marcar_electrodos:
        _esferas(p, d['cage_V'], R_CAGE, color='#2f3439')


def _camara(p, vector, escala=None, foco=None):
    p.view_vector(vector, viewup=(0, 0, 1))
    p.reset_camera()
    if foco is not None:
        p.camera.focal_point = foco
        p.camera.position = np.asarray(foco) + 1000 * np.asarray(vector, float) / np.linalg.norm(vector)
    if escala is not None:
        p.camera.parallel_scale = escala


def _captura(p, margen=14):
    img = p.screenshot(transparent_background=True, return_img=True)
    p.close()
    a = img[..., 3] > 20
    f, c = np.where(a.any(1))[0], np.where(a.any(0))[0]
    return img[max(f[0]-margen, 0):f[-1]+margen, max(c[0]-margen, 0):c[-1]+margen]


def render_modelo(d, f, vector, vl):
    """Torso semitransparente, 192 electrodos coloreados por su medida y cage coloreado por potencial."""
    p = _plotter((1400, 1700))
    _torso(p, d, 0.17)
    _esferas(p, d['el'], R_ELECTRODO, d['Y'][:, f], vl['torso'])
    _cage(p, d, d['X'][:, f], vl['cage'])
    _camara(p, vector)
    return _captura(p)


def render_panel_torso(d, f, vector, vl, escala, foco):
    p = _plotter((1400, 1500))
    _torso(p, d, 0.14)
    _esferas(p, d['el'], R_ELECTRODO, d['Y'][:, f], vl['torso'])
    _camara(p, vector, escala, foco)
    return _captura(p)


def render_panel_cage(d, f, vector, vl, escala, foco):
    p = _plotter((1400, 1500))
    _cage(p, d, d['X'][:, f], vl['cage'], marcar_electrodos=True)
    _camara(p, vector, escala, foco)
    return _captura(p)


def render_cage_vista(d, f, vector, vlim, escala, foco):
    p = _plotter((1400, 1500))
    _cage(p, d, d['X'][:, f], vlim)
    _camara(p, vector, escala, foco)
    return _captura(p)


def render_integrada(d, f, vl):
    """Malla cerrada con sus nodos que no son electrodos, 192 electrodos coloreados y cage con sus 599 electrodos."""
    p = _plotter((1600, 1800))
    _torso(p, d, 0.15)
    otros = np.setdiff1d(np.arange(len(d['torso_V'])), d['idx_el'])
    _esferas(p, d['torso_V'][otros], R_NODO, color=GRIS_NODO)
    _esferas(p, d['el'], R_ELECTRODO, d['Y'][:, f], vl['torso'])
    _cage(p, d, d['X'][:, f], vl['cage'], marcar_electrodos=True)
    _camara(p, OBLICUA)
    return _captura(p)


# ---------------------------------------------------------------- composición 2D

def _barra(fig, rect, vlim, etiqueta, orient='vertical', cmap=CMAP):
    cax = fig.add_axes(rect)
    cb = fig.colorbar(plt.cm.ScalarMappable(Normalize(-vlim, vlim), cmap), cax=cax, orientation=orient)
    txt = lambda v: f'{v:g}'.replace('-', '−')
    cb.set_ticks([-vlim, 0, vlim])
    cb.set_ticklabels([txt(-vlim), '0', txt(vlim)])
    cb.outline.set_linewidth(0.4)
    cb.ax.tick_params(labelsize=6.5, width=0.4, length=2, pad=1.5)
    cb.set_label(etiqueta, fontsize=7, labelpad=2)


def _guardar(fig, nombre):
    OUT.mkdir(parents=True, exist_ok=True)
    rutas = []
    for sufijo, transparente in (('', False), ('_transparente', True)):
        ruta = OUT / f'{nombre}{sufijo}.png'
        fig.savefig(ruta, dpi=DPI, transparent=transparente, facecolor='none' if transparente else 'white',
                    bbox_inches='tight', pad_inches=0.03)
        rutas.append(ruta)
    plt.close(fig)
    return rutas


def _figura_con_barras(img, alto, ancho_extra):
    h, w = img.shape[:2]
    fig = plt.figure(figsize=(alto * w / h + ancho_extra, alto))
    frac = alto * w / h / fig.get_figwidth()
    ax = fig.add_axes([0, 0, frac, 1])
    ax.imshow(img)
    ax.set_axis_off()
    return fig, frac


def _dos_barras(fig, x0, vl, y0=0.12, alto=0.30, sep=0.44):
    ancho = 0.075 / fig.get_figwidth()
    _barra(fig, [x0, y0 + sep, ancho, alto], vl['cage'], 'Cage (mV)', cmap=CMAP_CAGE)
    _barra(fig, [x0, y0, ancho, alto], vl['torso'], 'Torso (mV)')


def figura_vista(d, f, clave, vl):
    fig, frac = _figura_con_barras(render_modelo(d, f, VISTAS[clave], vl), 3.6, 0.8)
    _dos_barras(fig, frac + 0.04, vl)
    return _guardar(fig, f'dataset_vista_{clave}_f{f}')


def figura_modalidades(d, f, vl):
    vector = VISTAS['ymas']
    # misma escala ortográfica y mismo foco en ambos paneles: tamaños relativos reales
    todos = np.vstack([d['torso_V'], d['cage_V']])
    escala = 0.56 * max(np.ptp(todos[:, 2]), np.ptp(todos[:, 0]) * 1500 / 1400) + R_ELECTRODO
    foco = 0.5 * (todos.min(0) + todos.max(0))
    paneles = [(render_panel_torso(d, f, vector, vl, escala, foco), f'Torso · {len(d["el"])} electrodes', vl['torso'], 'Torso (mV)'),
               (render_panel_cage(d, f, vector, vl, escala, foco), f'Cage · {len(d["cage_V"])} electrodes', vl['cage'], 'Cage (mV)')]
    H = max(img.shape[0] for img, *_ in paneles)
    anchos = [img.shape[1] for img, *_ in paneles]
    fig, axs = plt.subplots(1, 2, figsize=(6.4, 6.4 * H / sum(anchos) * 1.12 + 0.7),
                            gridspec_kw=dict(wspace=0.12, width_ratios=anchos))
    for ax, (img, titulo, vlim, etiqueta) in zip(axs, paneles):
        h, w = img.shape[:2]
        ax.imshow(img, extent=(0, w, 0, h))
        ax.set_xlim(0, w)
        ax.set_ylim(0, H)
        ax.set_axis_off()
        ax.set_title(titulo, fontsize=8.5, pad=3)
        pos = ax.get_position()
        ancho = min(0.7 * pos.width, 0.26)
        _barra(fig, [pos.x0 + (pos.width - ancho) / 2, pos.y0 - 0.065, ancho, 0.022], vlim, etiqueta, orient='horizontal', cmap=CMAP_CAGE if etiqueta == 'Cage (mV)' else CMAP)
    return _guardar(fig, f'dataset_modalidades_f{f}')


def figura_cage_vistas(d, f, vl):
    vertices = d['cage_V']
    escala = 0.56 * max(np.ptp(vertices[:, 2]), np.ptp(vertices[:, 1]) * 1500 / 1400)
    foco = 0.5 * (vertices.min(0) + vertices.max(0))
    paneles = [render_cage_vista(d, f, vector, vl['cage'], escala, foco)
               for vector in ((1, 0, 0), (-1, 0, 0))]
    alto = max(img.shape[0] for img in paneles)
    anchos = [img.shape[1] for img in paneles]
    fig, axs = plt.subplots(1, 2, figsize=(6.4, 6.4 * alto / sum(anchos) * 1.12 + 0.7),
                            gridspec_kw=dict(wspace=0.12, width_ratios=anchos))
    for ax, img, titulo in zip(axs, paneles, ('View from +x', 'View from −x')):
        h, w = img.shape[:2]
        ax.imshow(img, extent=(0, w, 0, h))
        ax.set_xlim(0, w)
        ax.set_ylim(0, alto)
        ax.set_axis_off()
        ax.set_title(titulo, fontsize=8.5, pad=3)
    y_barra = min(ax.get_position().y0 for ax in axs) - 0.022 - 0.05 / fig.get_figheight()
    _barra(fig, [0.30, y_barra, 0.40, 0.022], vl['cage'], 'Potential (mV)', orient='horizontal', cmap=CMAP_CAGE)
    return _guardar(fig, f'dataset_cage_vistas_f{f}')


def figuras_integradas(d, f, vl):
    img = render_integrada(d, f, vl)
    h, w = img.shape[:2]
    # presentación: solo el render, sin textos, leyendas ni barras
    fig = plt.figure(figsize=(4.0 * w / h, 4.0))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(img)
    ax.set_axis_off()
    rutas = _guardar(fig, f'dataset_integrada_presentacion_f{f}')
    # artículo: leyenda y barras mínimas
    fig, frac = _figura_con_barras(img, 3.8, 2.0)
    marcadores = [Line2D([], [], ls='', marker='o', ms=2.2, color=GRIS_NODO,
                         label=f'Closed-mesh nodes ({len(d["torso_V"])}; {len(d["el"])} are electrodes)'),
                  Line2D([], [], ls='', marker='o', ms=5, mfc='#d6604d', mec='#7a2e26', mew=0.4,
                         label=f'Torso electrodes ({len(d["el"])})'),
                  Line2D([], [], ls='', marker='o', ms=2.2, color='#2f3439', label=f'Cage electrodes ({len(d["cage_V"])})')]
    fig.legend(handles=marcadores, loc='upper left', bbox_to_anchor=(frac + 0.01, 0.97), fontsize=6.5,
               frameon=False, handletextpad=0.4, borderaxespad=0)
    _dos_barras(fig, frac + 0.05, vl, y0=0.08, alto=0.26, sep=0.36)
    return rutas + _guardar(fig, f'dataset_integrada_articulo_f{f}')


def main():
    d = datos()
    f_desc, criterio = frame_descriptivo(d['X'], d['Y'])
    rutas, por_frame = [], {}
    for f in (f_desc, FRAME_EXPERIMENTAL):
        x, y = d['X'][:, f], d['Y'][:, f]
        vl = {'cage': _escala(x), 'torso': _escala(y)}
        for clave in VISTAS:
            rutas += figura_vista(d, f, clave, vl)
        rutas += figura_modalidades(d, f, vl)
        rutas += figura_cage_vistas(d, f, vl)
        rutas += figuras_integradas(d, f, vl)
        por_frame[str(f)] = {'uso': 'descriptivo' if f == f_desc else 'comparaciones experimentales',
                             'cage_mV': {'min': float(x.min()), 'max': float(x.max()), 'clim': vl['cage']},
                             'torso_mV': {'min': float(y.min()), 'max': float(y.max()), 'clim': vl['torso']}}
    fuentes = [ROOT / 'Meshes/tank_771_closed.mat', ROOT / 'Meshes/tank_192.mat', ROOT / 'Meshes/cage.mat',
               ROOT / f'Interventions/{GRUPO}/Torso/rsm15may02-ts-{RUN:04d}.mat',
               ROOT / f'Interventions/{GRUPO}/Cage/rsm15may02-cage-{RUN:04d}.mat']
    params = dict(grupo=GRUPO, run=RUN, frames_run=d['frames'], etiqueta_run=d['etiqueta'],
                  frame_experimental=FRAME_EXPERIMENTAL, frame_descriptivo=f_desc,
                  criterio_frame_descriptivo='argmax_t min(std_espacial_cage(t)/max, std_espacial_torso(t)/max)',
                  criterio=criterio, frames=por_frame,
                  unidades={'coordenadas': 'mm', 'potenciales': 'mV'},
                  n_puntos={'nodos_torso_cerrado': 771, 'electrodos_torso': 192, 'electrodos_cage': 599,
                            'electrodos_torso_en_nodos_de_la_malla': 192},
                  orientacion='vistas nombradas por eje (+y, −y); anterior/posterior no documentado en el dataset',
                  salidas=[str(r.relative_to(BASE)) for r in rutas])
    manifiesto = BASE / 'docs/paper/figuras/manifiesto.json'
    data = json.loads(manifiesto.read_text())
    data['dataset_utah2002'] = {'script': 'tools/figuras_dataset_utah2002.py',
                                'fuentes_sha256': {str(p.relative_to(BASE)): hashlib.sha256(p.read_bytes()).hexdigest() for p in fuentes},
                                'parametros_y_cifras': params}
    manifiesto.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({k: params[k] for k in ('frame_descriptivo', 'criterio', 'frames')}, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
