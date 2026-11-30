"""Figuras de los pilotos ya corridos (sin historia por generación): python -m tools.figuras_preliminares"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from .correr_nsga2 import DESTINO, KS_REF

FIG = DESTINO / 'figuras'
ESTILO = Path.home() / '.claude/skills/scientific-visualization/assets/publication.mplstyle'
PLIEGUES = ('Control', 'I1', 'I2', 'I3')
C = {'nsga2': '#0072B2', 'nsga2_3obj': '#D55E00', 'hibrido': '#009E73', 'voronoi': '#CC79A7', 'prueba': '#E69F00'}


def leer(nombre):
    return json.loads((DESTINO / nombre).read_text())


def guardar(fig, nombre):
    FIG.mkdir(parents=True, exist_ok=True)
    for ext in ('png', 'pdf'):
        fig.savefig(FIG / f'{nombre}.{ext}', dpi=200, bbox_inches='tight')
    plt.close(fig)


def frente_2obj(n):
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.4), layout='constrained', sharex=True, sharey=True)
    for ax, p in zip(axs.ravel(), PLIEGUES):
        f, ref = n[p]['frente'], n[p]['referencias']
        K = [r['K'] for r in f]
        ax.plot(K, [r['re_entrenamiento'] for r in f], color=C['nsga2'], lw=1.5, drawstyle='steps-post',
                label='NSGA-II: frente (RE entrenamiento)')
        ax.plot(K, [r['re_prueba'] for r in f], ls='none', marker='o', ms=3, color=C['prueba'],
                label='NSGA-II: mismos individuos, RE prueba')
        for m, mk in (('hibrido', 's'), ('voronoi', 'D')):
            ax.plot(KS_REF, [ref[f'{m}_{k}']['re_prueba'] for k in KS_REF], marker=mk, ms=5, lw=0.8, color=C[m],
                    label=f'{m.capitalize()}, RE prueba')
        ax.axhline(ref['hibrido_192']['re_prueba'], color='black', ls='--', lw=0.8, label='192 electrodos, RE prueba')
        ax.set(title=f'Prueba = {p}', ylim=(0.35, 0.8), xlim=(0, 100))
    for ax in axs[1]:
        ax.set_xlabel('K (electrodos)')
    for ax in axs[:, 0]:
        ax.set_ylabel('RE')
    axs[0, 0].legend(loc='upper right', frameon=False, fontsize=6.5)
    fig.text(0.5, -0.01, 'Semilla 0, población 100, 300 generaciones. Eje y recortado en 0.80 (K ≲ 6 queda por encima).',
             ha='center', va='top', fontsize=6.5)
    guardar(fig, 'pre_frente_2obj')


def controles(n, limpios, pond):
    """RE prueba medio (4 pliegues) por K: híbrido, híbrido sin canales malos, híbrido ponderado, NSGA-II."""
    filas = {
        'Híbrido': [np.mean([limpios[p][f'hibrido_{k}'] for p in PLIEGUES]) for k in KS_REF],
        'Híbrido sin canales malos': [np.mean([limpios[p][f'hibrido_limpio_{k}'] for p in PLIEGUES]) for k in KS_REF],
        'Híbrido ponderado (área)': [np.mean([pond[p][f'area_{k}'] for p in PLIEGUES]) for k in KS_REF],
        'Híbrido ponderado (4 vecinos)': [np.mean([pond[p][f'knn_{k}'] for p in PLIEGUES]) for k in KS_REF],
        'NSGA-II (2 obj.)': [np.mean([limpios[p][f'nsga2_{k}'] for p in PLIEGUES]) for k in KS_REF],
    }
    estilos = [('#009E73', 's', '-'), ('#009E73', 'v', '--'), ('#CC79A7', 'D', ':'), ('#CC79A7', '^', '-.'),
               ('#0072B2', 'o', '-')]
    fig, ax = plt.subplots(figsize=(4.6, 3.2), layout='constrained')
    for (nombre, y), (col, mk, ls) in zip(filas.items(), estilos):
        ax.plot(KS_REF, y, color=col, marker=mk, ls=ls, ms=4, lw=1, label=nombre)
    completo = np.mean([limpios[p]['completo'] for p in PLIEGUES])
    limpio = np.mean([limpios[p]['completo_limpio'] for p in PLIEGUES])
    ax.axhline(completo, color='black', ls='--', lw=0.8, label=f'192 electrodos ({completo:.3f})')
    ax.axhline(limpio, color='0.5', ls=':', lw=0.8, label=f'192 sin canales malos ({limpio:.3f})')
    ax.set(xlabel='K (electrodos)', ylabel='RE prueba (media 4 pliegues)', xticks=KS_REF)
    ax.legend(frameon=False, fontsize=6.5, loc='upper right')
    guardar(fig, 'pre_controles')


def robustez(rob):
    claves = (('re_prueba', 'Intacto'), ('re_prueba_perdida_aleatoria', 'Pérdida aleatoria 20 %'),
              ('re_prueba_perdida_informativa', 'Pérdida informativa 20 %'))

    def mejor3(p, k):
        return min((f for f in rob[p]['frente'] if f['K'] <= k), key=lambda f: f['re_entrenamiento_robusto'])

    metodos = (('Híbrido', lambda p, k: rob[p]['referencias'][f'hibrido_{k}'], C['hibrido'], 's'),
               ('NSGA-II 2 obj.', lambda p, k: rob[p]['referencias'][f'nsga2_2obj_{k}'], C['nsga2'], 'o'),
               ('NSGA-II 3 obj.', mejor3, C['nsga2_3obj'], '^'))
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.7), layout='constrained', sharey=True)
    for ax, (clave, titulo) in zip(axs, claves):
        for nombre, get, col, mk in metodos:
            ax.plot(KS_REF, [np.mean([get(p, k)[clave] for p in PLIEGUES]) for k in KS_REF],
                    color=col, marker=mk, ms=4, lw=1, label=nombre)
        ax.set(title=titulo, xlabel='K (electrodos)', xticks=KS_REF)
    axs[0].set_ylabel('RE prueba (media 4 pliegues)')
    axs[0].legend(frameon=False, fontsize=6.5)
    fig.text(0.5, -0.02, 'Pérdida aleatoria: 20 patrones no vistos al optimizar. Informativa: quitar los de mayor '
             'apalancamiento. λ fijado con el conjunto intacto.', ha='center', va='top', fontsize=6.5)
    guardar(fig, 'pre_robustez')


def frente_3obj(rob):
    fig, axs = plt.subplots(2, 4, figsize=(7.2, 4.2), layout='constrained', sharex=True, sharey=True)
    for j, p in enumerate(PLIEGUES):
        f = rob[p]['frente']
        sc = axs[0, j].scatter([r['re_entrenamiento'] for r in f], [r['re_entrenamiento_robusto'] for r in f],
                               c=[r['K'] for r in f], cmap='viridis', s=8, vmin=0, vmax=80)
        axs[0, j].plot([0.35, 1], [0.35, 1], color='0.5', ls=':', lw=0.6)
        axs[0, j].set(title=f'Prueba = {p}', xlim=(0.38, 0.8), ylim=(0.38, 0.8))
        axs[1, j].scatter([r['re_prueba'] for r in f], [r['re_prueba_perdida_aleatoria'] for r in f],
                          c=[r['K'] for r in f], cmap='viridis', s=8, vmin=0, vmax=80)
        axs[1, j].plot([0.35, 1], [0.35, 1], color='0.5', ls=':', lw=0.6)
        axs[1, j].set_xlabel('RE intacto')
    axs[0, 0].set_ylabel('Entrenamiento\nRE con pérdida')
    axs[1, 0].set_ylabel('Prueba\nRE con pérdida')
    fig.colorbar(sc, ax=axs, label='K (electrodos)', shrink=0.8)
    fig.text(0.5, -0.01, 'Frente 3D (semilla 0) proyectado sobre los dos RE, color = K. Punteado: RE con pérdida = RE intacto.',
             ha='center', va='top', fontsize=6.5)
    guardar(fig, 'pre_frente_3obj')


def main():
    plt.style.use(ESTILO)
    n = leer('nsga2_piloto.json')['pliegues']
    rob = leer('nsga2_robusto.json')['pliegues']
    frente_2obj(n)
    controles(n, leer('canales_limpios.json')['pliegues'], leer('tikhonov_ponderado.json')['pliegues'])
    robustez(rob)
    frente_3obj(rob)


if __name__ == '__main__':
    main()
