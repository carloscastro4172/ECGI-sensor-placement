"""Figuras e hipervolumen de las corridas NSGA-II con historia (docs/resultados/nsga2_historia/).

Ejecutar tras correr_nsga2_historia para las 5 semillas y ambas variantes:
  python -m tools.figuras_nsga2
Hipervolumen: objetivos de entrenamiento normalizados (RE, [RE con pérdida], K/192), referencia 1.1 por eje,
sobre la población completa de cada generación (los dominados no suman).
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from pymoo.indicators.hv import HV

from .correr_nsga2 import DESTINO, KS_REF

HIST = DESTINO / 'nsga2_historia'
FIG = DESTINO / 'figuras'
ESTILO = Path.home() / '.claude/skills/scientific-visualization/assets/publication.mplstyle'
SEMILLAS = range(5)
PLIEGUES = ('Control', 'I1', 'I2', 'I3')
VARIANTES = {'2obj': 'NSGA-II 2 obj.', '3obj': 'NSGA-II 3 obj.'}
# Okabe-Ito, orden fijo por entidad (validado con dataviz/validate_palette.js; verde↔púrpura lleva marcador distinto)
COLOR = {'2obj': '#0072B2', '3obj': '#D55E00', 'hibrido': '#009E73', 'voronoi': '#CC79A7', 'prueba': '#E69F00'}
MARCA = {'hibrido': 's', 'voronoi': 'D', 'prueba': 'o'}
REF = 1.1
CAJAS = [1, *range(25, 301, 25)]


def cargar():
    F, frentes = {}, {}
    for v in VARIANTES:
        for s in SEMILLAS:
            z = np.load(HIST / f'{v}_s{s}.npz')
            for p in PLIEGUES:
                F[v, s, p] = z[f'F_{p}']
            frentes[v, s] = json.loads((HIST / f'{v}_s{s}.json').read_text())
    return F, frentes


def normalizar(F):
    G = F.copy()
    G[..., -1] = G[..., -1] / 192
    return G


def hipervolumenes(F):
    hv = {}
    for (v, s, p), f in F.items():
        ind = HV(ref_point=np.full(f.shape[-1], REF))
        hv[v, s, p] = np.array([ind(g) for g in normalizar(f)])
    return hv


def verificar_reproducibilidad(frentes):
    """Semilla 0 debe reproducir las corridas ya reportadas."""
    previos = {'2obj': json.loads((DESTINO / 'nsga2_piloto.json').read_text())['pliegues'],
               '3obj': json.loads((DESTINO / 'nsga2_robusto.json').read_text())['pliegues']}
    resultado = {}
    for v, prev in previos.items():
        for p in PLIEGUES:
            a = sorted((r['K'], round(r['re_prueba'], 9)) for r in frentes[v, 0][p])
            b = sorted((r['K'], round(r['re_prueba'], 9)) for r in prev[p]['frente'])
            resultado[f'{v}_{p}'] = a == b
    return resultado


def curva_con_cajas(ax, series, color, etiqueta):
    """series: (corridas, generaciones). Línea = mediana; cajas = distribución entre corridas."""
    gen = np.arange(1, series.shape[1] + 1)
    ax.plot(gen, np.median(series, axis=0), color=color, lw=1.5, label=f'{etiqueta} (mediana)', zorder=3)
    ax.boxplot([series[:, g - 1] for g in CAJAS], positions=CAJAS, widths=9, manage_ticks=False,
               patch_artist=True, showfliers=True, zorder=2,
               boxprops=dict(facecolor='white', edgecolor=color, lw=0.8), medianprops=dict(color=color, lw=1),
               whiskerprops=dict(color=color, lw=0.8), capprops=dict(color=color, lw=0.8),
               flierprops=dict(marker='.', markersize=3, markeredgecolor=color))
    ax.set_xlabel('Generación')
    ax.set_xlim(-5, 310)


def fig_por_generacion(nombre, ylabel, datos, nota):
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8), layout='constrained')
    for ax, v in zip(axs, VARIANTES):
        curva_con_cajas(ax, datos[v], COLOR[v], VARIANTES[v])
        ax.set_title(VARIANTES[v])
        ax.set_ylabel(ylabel)
        ax.legend(loc='best', frameon=False)
    fig.text(0.5, -0.02, nota, ha='center', va='top', fontsize=6.5, wrap=True)
    guardar(fig, nombre)


def fig_frente_2obj(frentes):
    ref = json.loads((DESTINO / 'nsga2_piloto.json').read_text())['pliegues']
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.4), layout='constrained', sharex=True, sharey=True)
    for ax, p in zip(axs.ravel(), PLIEGUES):
        for s in SEMILLAS[1:]:
            f = frentes['2obj', s][p]
            ax.plot([r['K'] for r in f], [r['re_entrenamiento'] for r in f], color='0.75', lw=0.7,
                    drawstyle='steps-post', label='Frente entrenamiento, semillas 1–4' if s == 1 else None)
        f = frentes['2obj', 0][p]
        K = [r['K'] for r in f]
        ax.plot(K, [r['re_entrenamiento'] for r in f], color=COLOR['2obj'], lw=1.5, drawstyle='steps-post',
                label='Frente entrenamiento, semilla 0')
        ax.plot(K, [r['re_prueba'] for r in f], ls='none', marker=MARCA['prueba'], ms=3, color=COLOR['prueba'],
                label='Mismos individuos, RE prueba')
        for m in ('hibrido', 'voronoi'):
            ax.plot(KS_REF, [ref[p]['referencias'][f'{m}_{k}']['re_prueba'] for k in KS_REF], marker=MARCA[m],
                    ms=5, lw=0.8, color=COLOR[m], label=f'{m.capitalize()}, RE prueba')
        ax.axhline(ref[p]['referencias']['hibrido_192']['re_prueba'], color='black', ls='--', lw=0.8,
                   label='192 electrodos, RE prueba')
        ax.set_title(f'Prueba = {p}')
        ax.set_ylim(0.35, 0.80)
        ax.set_xlim(0, 100)
    for ax in axs[1]:
        ax.set_xlabel('K (electrodos)')
    for ax in axs[:, 0]:
        ax.set_ylabel('RE')
    axs[0, 0].legend(loc='upper right', frameon=False, fontsize=6.5)
    fig.text(0.5, -0.01, 'Eje y recortado en 0.80: los individuos con K ≲ 6 quedan por encima. '
             'λ de cada individuo elegido con los 3 grupos de entrenamiento.', ha='center', va='top', fontsize=6.5)
    guardar(fig, 'nsga2_frente_2obj')


BANDAS = ((12, 20), (28, 36), (56, 72))


def fig_frente_3obj(frentes):
    ref = json.loads((DESTINO / 'nsga2_robusto.json').read_text())['pliegues']
    # cortes: filas = banda de K, columnas = pliegue
    fig, axs = plt.subplots(len(BANDAS), 4, figsize=(7.2, 5.6), layout='constrained')
    for i, (lo, hi) in enumerate(BANDAS):
        kref = min(KS_REF, key=lambda k: abs(k - (lo + hi) / 2))
        for j, p in enumerate(PLIEGUES):
            ax = axs[i, j]
            for s in SEMILLAS:
                f = [r for r in frentes['3obj', s][p] if lo <= r['K'] <= hi]
                ax.scatter([r['re_entrenamiento'] for r in f], [r['re_entrenamiento_robusto'] for r in f],
                           s=8 if s == 0 else 5, color=COLOR['3obj'] if s == 0 else '0.7', zorder=3 if s == 0 else 2,
                           label=('Frente, semilla 0' if s == 0 else 'Frente, semillas 1–4' if s == 1 else None))
            h = ref[p]['referencias'][f'hibrido_{kref}']
            ax.plot(h['re_entrenamiento'], h['re_entrenamiento_robusto'], marker=MARCA['hibrido'], ms=6,
                    color=COLOR['hibrido'], ls='none', label=f'Híbrido (K={kref})')
            lim = [min(ax.get_xlim()[0], ax.get_ylim()[0]), max(ax.get_xlim()[1], ax.get_ylim()[1])]
            ax.plot(lim, lim, color='0.5', lw=0.5, ls=':')
            if i == 0:
                ax.set_title(f'Prueba = {p}')
            if j == 0:
                ax.set_ylabel(f'K∈[{lo},{hi}]\nRE con 20 % pérdida')
            if i == len(BANDAS) - 1:
                ax.set_xlabel('RE intacto')
    axs[0, 0].legend(loc='lower right', frameon=False, fontsize=6)
    fig.text(0.5, -0.01, 'Cortes del frente 3D (objetivos de entrenamiento). Línea punteada: RE con pérdida = RE intacto.',
             ha='center', va='top', fontsize=6.5)
    guardar(fig, 'nsga2_frente_3obj_cortes')

    # proyecciones K vs cada RE
    fig, axs = plt.subplots(2, 4, figsize=(7.2, 4.2), layout='constrained', sharex=True, sharey='row')
    for j, p in enumerate(PLIEGUES):
        for i, (clave, etiqueta) in enumerate((('re_entrenamiento', 'RE intacto'),
                                               ('re_entrenamiento_robusto', 'RE con 20 % pérdida'))):
            ax = axs[i, j]
            for s in SEMILLAS:
                f = frentes['3obj', s][p]
                ax.scatter([r['K'] for r in f], [r[clave] for r in f], s=6 if s == 0 else 4,
                           color=COLOR['3obj'] if s == 0 else '0.75', zorder=3 if s == 0 else 2,
                           label=('Frente, semilla 0' if s == 0 else 'Frente, semillas 1–4' if s == 1 else None))
            ax.plot(KS_REF, [ref[p]['referencias'][f'hibrido_{k}'][clave] for k in KS_REF], marker=MARCA['hibrido'],
                    ms=4, lw=0.8, color=COLOR['hibrido'], label='Híbrido')
            ax.set_ylim(0.38, 0.8)
            if i == 0:
                ax.set_title(f'Prueba = {p}')
            else:
                ax.set_xlabel('K (electrodos)')
            if j == 0:
                ax.set_ylabel(etiqueta)
    axs[0, 0].legend(loc='upper right', frameon=False, fontsize=6)
    fig.text(0.5, -0.01, 'Proyecciones del frente 3D sobre (K, RE) en entrenamiento. Eje y recortado en 0.80.',
             ha='center', va='top', fontsize=6.5)
    guardar(fig, 'nsga2_frente_3obj_proyecciones')

    fig = plt.figure(figsize=(7.2, 6.4), layout='constrained')
    for j, p in enumerate(PLIEGUES):
        ax = fig.add_subplot(2, 2, j + 1, projection='3d')
        f = [r for r in frentes['3obj', 0][p] if r['re_entrenamiento'] < 0.8]
        ax.scatter([r['re_entrenamiento'] for r in f], [r['re_entrenamiento_robusto'] for r in f],
                   [r['K'] for r in f], s=4, color=COLOR['3obj'])
        ax.set_title(f'Prueba = {p}')
        for eje, nombre in (('x', 'RE intacto'), ('y', 'RE con pérdida'), ('z', 'K')):
            getattr(ax, f'set_{eje}label')(nombre, labelpad=2)
        ax.tick_params(labelsize=6, pad=0)
        ax.view_init(elev=20, azim=-60)
    guardar(fig, 'nsga2_frente_3obj_3d')


def guardar(fig, nombre):
    FIG.mkdir(parents=True, exist_ok=True)
    for ext in ('png', 'pdf'):
        fig.savefig(FIG / f'{nombre}.{ext}', dpi=300, bbox_inches='tight')
    plt.close(fig)


def variabilidad_semillas(frentes):
    """RE de prueba del individuo con menor RE de entrenamiento (2obj) o robusto (3obj) y K' <= K, por semilla."""
    clave = {'2obj': 're_entrenamiento', '3obj': 're_entrenamiento_robusto'}
    out = {}
    for v in VARIANTES:
        for k in KS_REF:
            vals = [min((r for r in frentes[v, s][p] if r['K'] <= k), key=lambda r: r[clave[v]])['re_prueba']
                    for s in SEMILLAS for p in PLIEGUES]
            medias = [np.mean(vals[i * 4:(i + 1) * 4]) for i in range(len(SEMILLAS))]
            out[f'{v}_K{k}'] = {'media_pliegues_por_semilla': medias, 'min': min(medias), 'max': max(medias)}
    return out


def main():
    F, frentes = cargar()
    repro = verificar_reproducibilidad(frentes)
    print('reproduce semilla 0:', repro)
    hv = hipervolumenes(F)
    bajadas = {f'{v}_s{s}_{p}': int(np.sum(np.diff(h) < -1e-12)) for (v, s, p), h in hv.items()}
    print('generaciones con HV en descenso (por corrida, suma):', {v: sum(n for c, n in bajadas.items() if c.startswith(v))
                                                                   for v in VARIANTES})
    plt.style.use(ESTILO)
    corridas = lambda v: [(s, p) for s in SEMILLAS for p in PLIEGUES]  # noqa: E731
    hv_v = {v: np.array([hv[v, s, p] for s, p in corridas(v)]) for v in VARIANTES}
    re_v = {v: np.array([F[v, s, p][:, :, 0].min(axis=1) for s, p in corridas(v)]) for v in VARIANTES}
    k_v = {v: np.array([np.median(F[v, s, p][:, :, -1], axis=1) for s, p in corridas(v)]) for v in VARIANTES}
    n = len(SEMILLAS) * len(PLIEGUES)
    fig_por_generacion('nsga2_hv_vs_gen', 'Hipervolumen (normalizado)', hv_v,
                       f'n = {n} corridas (5 semillas × 4 pliegues). Objetivos de entrenamiento normalizados, K/192; '
                       f'referencia {REF} por eje. Los HV de 2 y 3 objetivos no son comparables entre sí.')
    fig_por_generacion('nsga2_re_vs_gen', 'RE mínimo de la población', re_v,
                       f'n = {n} corridas. RE de entrenamiento (intacto) del mejor individuo de cada generación; '
                       'por construcción suele tener K grande.')
    fig_por_generacion('nsga2_k_vs_gen', 'K mediano de la población', k_v,
                       f'n = {n} corridas. Mediana de K entre los 100 individuos de cada generación.')
    fig_frente_2obj(frentes)
    fig_frente_3obj(frentes)
    resumen = {
        'referencia_hv': REF, 'reproduce_semilla_0': repro, 'generaciones_hv_descenso': bajadas,
        'hv_final': {v: {'mediana': float(np.median(hv_v[v][:, -1])), 'q1': float(np.percentile(hv_v[v][:, -1], 25)),
                         'q3': float(np.percentile(hv_v[v][:, -1], 75))} for v in VARIANTES},
        'generacion_99pct_hv_final': {v: int(np.argmax(np.median(hv_v[v], 0) >= 0.99 * np.median(hv_v[v][:, -1])) + 1)
                                      for v in VARIANTES},
        'variabilidad_semillas_re_prueba': variabilidad_semillas(frentes),
    }
    (DESTINO / 'nsga2_hipervolumen.json').write_text(json.dumps(resumen, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: resumen[k] for k in ('hv_final', 'generacion_99pct_hv_final')}, indent=1))
    for c, r in resumen['variabilidad_semillas_re_prueba'].items():
        print(c, 'media de pliegues por semilla:', np.round(r['media_pliegues_por_semilla'], 3))


if __name__ == '__main__':
    main()


GEN_FRENTE = (1, 10, 25, 50, 100, 300)


def no_dominados(F):
    from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting
    return F[NonDominatedSorting().do(F, only_non_dominated_front=True)]


def fig_pareto(F):
    """Frentes de Pareto en el espacio de objetivos (entrenamiento), semilla 0.

    2 obj.: población final (gris) + frente no dominado en varias generaciones (azules, claro → oscuro).
    3 obj.: frente final en las tres proyecciones por pares, color = el tercer objetivo.
    """
    azules = plt.get_cmap('Blues')(np.linspace(0.35, 1, len(GEN_FRENTE)))
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.6), layout='constrained', sharex=True, sharey=True)
    for ax, p in zip(axs.ravel(), PLIEGUES):
        H = F['2obj', 0, p]
        ax.scatter(H[-1][:, 1], H[-1][:, 0], s=6, color='0.7', label='Población, gen. 300', zorder=1)
        for g, c in zip(GEN_FRENTE, azules):
            nd = no_dominados(H[g - 1])
            nd = nd[np.argsort(nd[:, 1])]
            ax.plot(nd[:, 1], nd[:, 0], color=c, lw=1.4 if g == 300 else 0.9, drawstyle='steps-post',
                    marker='o' if g == 300 else None, ms=2.5, label=f'Frente, gen. {g}', zorder=2)
        ax.set(title=f'Prueba = {p}', xlim=(0, 100), ylim=(0.38, 1.02))
    for ax in axs[1]:
        ax.set_xlabel('K (electrodos)  [objetivo 2]')
    for ax in axs[:, 0]:
        ax.set_ylabel('RE entrenamiento  [objetivo 1]')
    axs[0, 0].legend(loc='upper right', frameon=False, fontsize=6.5)
    fig.text(0.5, -0.01, 'NSGA-II 2 objetivos, semilla 0. Frente = individuos no dominados de la población en esa generación.',
             ha='center', va='top', fontsize=6.5)
    guardar(fig, 'nsga2_pareto_2obj')

    pares = ((2, 0, 1, 'K', 'RE intacto', 'RE con pérdida'), (2, 1, 0, 'K', 'RE con pérdida', 'RE intacto'),
             (0, 1, 2, 'RE intacto', 'RE con pérdida', 'K'))
    fig, axs = plt.subplots(4, 3, figsize=(7.2, 8.4), layout='constrained')
    fr = {p: (lambda nd: nd[nd[:, 0] < 0.8])(no_dominados(F['3obj', 0, p][-1])) for p in PLIEGUES}
    todos = np.vstack(list(fr.values()))
    for j, (x, y, c, xl, yl, cl) in enumerate(pares):
        for i, p in enumerate(PLIEGUES):
            nd, ax = fr[p], axs[i, j]
            sc = ax.scatter(nd[:, x], nd[:, y], c=nd[:, c], cmap='viridis', s=7,
                            vmin=todos[:, c].min(), vmax=todos[:, c].max())
            ax.set(xlabel=xl if i == 3 else None, ylabel=f'{p}\n{yl}' if j == 0 else yl)
            if x == 0:
                lim = (nd[:, :2].min() - 0.01, nd[:, :2].max() + 0.01)
                ax.plot(lim, lim, color='0.5', ls=':', lw=0.6)
        fig.colorbar(sc, ax=axs[:, j], location='top', label=f'color = {cl}', shrink=0.8, aspect=30)
    fig.text(0.5, -0.005, 'NSGA-II 3 objetivos, semilla 0: frente no dominado final (gen. 300) en las tres proyecciones por pares; '
             'el color es el objetivo restante. Se omiten individuos con RE > 0.8 (K ≲ 6).', ha='center', va='top', fontsize=6.5)
    guardar(fig, 'nsga2_pareto_3obj')
