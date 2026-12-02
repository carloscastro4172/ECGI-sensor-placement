"""Figuras y cifras del informe de simetría (docs/informe_simetria/). Lee docs/resultados/simetria_hof.json.

Uso: uv run --with numpy --with scipy --with matplotlib python -m tools.figuras_simetria
Estilo: skill scientific-visualization (publication.mplstyle, Okabe-Ito); secuencial de un tono para frecuencias,
divergente con punto medio gris para diferencias. Color siempre acompañado de marcador o etiqueta.
"""
import json
import os
import re
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, Normalize, TwoSlopeNorm
from matplotlib.lines import Line2D

from . import analisis_simetria_hof as H

OUT = H.BASE / 'docs/informe_simetria'
FIGD = OUT / 'figuras'
ESTILO = Path.home() / '.claude/skills/scientific-visualization/assets/publication.mplstyle'
COL, MK = {'2obj': '#0072B2', '3obj': '#D55E00'}, {'2obj': 'o', '3obj': 's'}
SEQ = LinearSegmentedColormap.from_list('seq', ['#d6e6f4', '#0072B2', '#002a45'])
DIV = LinearSegmentedColormap.from_list('div', ['#D55E00', '#e8e8e8', '#0072B2'])
NO_USADO, TOL, W = '#d9d9d9', 25.0, 170 / 25.4  # mm de tolerancia de emparejamiento; ancho de página en pulgadas
TXT = {'sagital_mejor_plano': 'Especular, plano del layout', 'sagital_max_phi': 'Especular, mejor plano (máx. φ)',
       'transversal': 'Especular arriba/abajo', 'puntual': 'Puntual (x → −x)', 'rot180': 'Rotación 180°',
       'fourier_m1': 'Armónico m=1', 'fourier_m2': 'Armónico m=2', 'fourier_m3': 'Armónico m=3',
       'fourier_m4': 'Armónico m=4', 'dist_media_corazon': 'Distancia media al corazón',
       'desplaz_centroide': 'Desplazamiento del centroide', 'frac_lado_+normal': 'Fracción en el lado +normal',
       'frac_z>0': 'Fracción con z>0', 'max_hueco_azimut': 'Mayor hueco en azimut'}


def guardar(fig, nombre):
    FIGD.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGD / f'{nombre}.pdf')
    fig.savefig(FIGD / f'{nombre}.png', dpi=200)
    plt.close(fig)


def corr(a, b):
    return float(np.corrcoef(a, b)[0, 1]) if len(a) > 3 and a.std() > 0 and b.std() > 0 else np.nan


def desenrollado(ax, th, z, v, cmap, norm, mascara=None, s=34):
    """Azimut–z. Los no usados (v==0) van en gris; `mascara` True = sin pareja válida (gris con cruz)."""
    nulo = (v == 0) if mascara is None else mascara
    ax.scatter(th[nulo], z[nulo], s=s * 0.6, c=NO_USADO, marker='o', lw=0)
    sc = ax.scatter(th[~nulo], z[~nulo], s=s, c=v[~nulo], cmap=cmap, norm=norm, edgecolors='k', linewidths=0.2)
    ax.set(xlim=(-190, 190), xticks=[-180, -90, 0, 90, 180])
    return sc


def main():
    J = json.load(open(H.RES / 'simetria_hof.json'))
    ind = J['individuos']
    root = os.environ.get('UTAH2002_DIR', H.BASE / 'Dataset/Utah-2002-05-15')
    P, _ = H.marco(root)
    R = H.reflexiones(P)
    k0 = int(round(J['plano_sagital_phi_deg'] / 5))
    th = np.degrees(np.arctan2(P[:, 1], P[:, 0]))
    z = P[:, 2]
    V = ('2obj', '3obj')
    S = {v: [i['indices'] for i in ind if i['variante'] == v] for v in V}
    freq = {}
    for v in V:
        f = np.zeros(len(P))
        for s in S[v]:
            f[s] += 1 / len(S[v])
        freq[v] = f
    # eje del armónico m=2 (fase media) por variante
    a2 = {v: np.degrees(np.angle(sum(np.exp(2j * np.radians(th[s])).sum() for s in S[v]))) / 2 for v in V}

    # r(φ) del consenso 2obj con cada plano espejo (solo planos con >= 75 % de electrodos emparejados a <= TOL)
    f2 = freq['2obj']
    # los electrodos sobre el plano (pareja = ellos mismos) se excluyen: coinciden consigo mismos por construcción
    ids = np.arange(len(P))
    valido = lambda j, d: (d <= TOL) & (j != ids)  # noqa: E731
    r_phi, n_phi = [], []
    for k in range(len(H.PHIS)):
        j, d = R[f'phi{k}']
        m = valido(j, d)
        r_phi.append(corr(f2[m], f2[j][m]) if m.mean() >= 0.5 else np.nan)
        n_phi.append(int(m.sum()))
    r_phi, n_phi = np.array(r_phi), np.array(n_phi)
    bien = n_phi >= 0.75 * len(P)  # planos que el layout cumple: >= 75 % de electrodos con pareja
    k_star = int(np.nanargmax(np.where(bien, r_phi, -np.inf)))
    j180, d180 = R['rot180']
    m180 = valido(j180, d180)
    r180 = corr(f2[m180], f2[j180][m180])
    res = J['residuo_layout_mm']

    with plt.style.context(str(ESTILO)):
        plt.rcParams.update({'font.size': 8, 'axes.titlesize': 8, 'savefig.bbox': 'tight'})

        # ---- F1: consenso en el cilindro desenrollado, con plano espejo del layout y eje m=2 ----
        fig, ax = plt.subplots(1, 2, figsize=(W, 3.3), sharey=True, layout='constrained')
        for a, v in zip(ax, V):
            sc = desenrollado(a, th, z, freq[v], SEQ, Normalize(0, 1))
            for x in (-90, 90):
                a.axvline(x, color='0.35', ls='--', lw=0.9)
            for x in (a2[v], a2[v] + (180 if a2[v] < 0 else -180)):
                a.axvline(x, color='k', lw=1.6)
            a.set(title=f'{v} (n = {len(S[v])} individuos)', xlabel='Azimut (°)')
        ax[0].set_ylabel('z a lo largo del eje del corazón (mm)')
        fig.colorbar(sc, ax=ax, label='Frecuencia con que el electrodo está en el individuo', shrink=0.9)
        ax[0].legend(handles=[Line2D([], [], color='0.35', ls='--', lw=0.9, label='plano espejo del layout'),
                              Line2D([], [], color='k', lw=1.6, label='eje del armónico m=2'),
                              Line2D([], [], marker='o', color=NO_USADO, ls='', label='nunca elegido')],
                     loc='lower left', frameon=True, framealpha=0.9, fontsize=6.5)
        guardar(fig, 'f1_consenso')

        # ---- F2: rosa polar de la tasa de selección por sector de 30° ----
        sec = ((th + 180) // 30).astype(int) % 12
        disp = np.bincount(sec, minlength=12)
        tasa = lambda s: np.bincount(sec[s], minlength=12) / disp  # noqa: E731
        rng = np.random.default_rng(0)
        fig = plt.figure(figsize=(W, 3.4), layout='constrained')
        tops = []
        for q, v in enumerate(V):
            ks = [len(s) for s in S[v]]
            nul = np.array([np.mean([tasa(rng.choice(192, k, replace=False)) for k in ks], 0) for _ in range(1000)])
            lo, hi = np.percentile(nul, [5, 95], axis=0)
            obs = np.mean([tasa(s) for s in S[v]], 0)
            tops.append((v, obs, lo, hi))
        rmax = 1.08 * max(max(o.max(), h.max()) for _, o, _, h in tops)
        for q, (v, obs, lo, hi) in enumerate(tops):
            a = fig.add_subplot(1, 2, q + 1, projection='polar')
            c = np.radians(-180 + 15 + 30 * np.arange(12))
            a.bar(c, obs, width=np.radians(30), color=COL[v], alpha=0.85, edgecolor='white', lw=0.8)
            for s in range(12):
                t = np.linspace(c[s] - np.radians(15), c[s] + np.radians(15), 8)
                a.fill_between(t, lo[s], hi[s], color='k', alpha=0.28, lw=0)
            a.set(ylim=(0, rmax), title=f'{v}', yticks=[0.2, 0.4, 0.6])
            a.set_rlabel_position(-20)
            a.tick_params(labelsize=6.5)
        fig.legend(handles=[Line2D([], [], color='k', alpha=0.4, lw=6, label='nulo aleatorio (banda 5–95 %)'),
                            matplotlib.patches.Patch(color=COL['2obj'], label='2obj'),
                            matplotlib.patches.Patch(color=COL['3obj'], label='3obj')], loc='outside lower center', ncol=3)
        fig.suptitle('Tasa de selección por sector de azimut: electrodos elegidos / disponibles (media de 20 individuos)', fontsize=8)
        guardar(fig, 'f2_rosa')

        # ---- F3: consenso frente a su imagen especular (plano del layout y plano de mayor correlación) ----
        fig, ax = plt.subplots(2, 3, figsize=(W, 5.2), sharex=True, sharey=True, layout='constrained')
        fila = []
        for r, (k, nom) in enumerate(((k0, 'plano del layout'), (k_star, 'plano de máxima correlación'))):
            j, d = R[f'phi{k}']
            sin = ~valido(j, d)
            fe = f2[j]
            pre = f'{np.degrees(H.PHIS[k]):.0f}°'
            s1 = desenrollado(ax[r, 0], th, z, f2, SEQ, Normalize(0, 1))
            desenrollado(ax[r, 1], th, z, fe, SEQ, Normalize(0, 1), mascara=sin | (fe == 0))
            s3 = desenrollado(ax[r, 2], th, z, f2 - fe, DIV, TwoSlopeNorm(0, -1, 1), mascara=sin)
            ax[r, 0].set(ylabel=f'Plano φ = {pre}\n({nom})\nz (mm)', title='Consenso f(i)' if r == 0 else None)
            if r == 0:
                ax[r, 1].set_title('Imagen especular f(espejo(i))')
                ax[r, 2].set_title('Diferencia f − f(espejo)')
            ax[r, 2].text(0.02, 0.02, f'sin pareja válida: {int(sin.sum())} de 192', transform=ax[r, 2].transAxes, fontsize=6.5)
            fila.append((s1, s3))
        for a in ax[1]:
            a.set_xlabel('Azimut (°)')
        fig.colorbar(fila[0][0], ax=ax[:, :2], label='Frecuencia', shrink=0.8)
        fig.colorbar(fila[0][1], ax=ax[:, 2], label='Diferencia', shrink=0.8)
        guardar(fig, 'f3_espejo')

        # ---- F4: correlación consenso–imagen: dispersión y r en función del plano ----
        fig, ax = plt.subplots(1, 3, figsize=(W, 2.9), layout='constrained')
        jit = np.random.default_rng(1)
        for a, (nom, key) in zip(ax[:2], (('Espejo φ=0°', f'phi{k0}'), ('Rotación 180°', 'rot180'))):
            j, d = R[key]
            m = valido(j, d)
            a.scatter(f2[m] + jit.uniform(-.012, .012, m.sum()), f2[j][m] + jit.uniform(-.012, .012, m.sum()),
                      s=12, c=COL['2obj'], alpha=0.55, lw=0)
            a.plot([0, 1], [0, 1], color='0.4', lw=0.8)
            a.set(xlabel='f(i)', ylabel='f(imagen de i)', title=f'{nom}: r = {corr(f2[m], f2[j][m]):.2f} (n = {m.sum()})'.replace('Rotación','Rot.'), xlim=(-.03, 1.03), ylim=(-.03, 1.03))
        ax[2].plot(np.degrees(H.PHIS), r_phi, color='0.6', lw=0.8, marker='o', ms=3, mfc='white', label='espejo: plano poco cumplido por el layout')
        ax[2].plot(np.degrees(H.PHIS[bien]), r_phi[bien], ls='', marker='o', ms=4.5, color=COL['2obj'], label='espejo: layout simétrico (≥ 75 % con pareja)')
        ax[2].axhline(r180, color=COL['3obj'], ls='--', lw=1.2, label='rotación 180°')
        ax[2].plot(np.degrees(H.PHIS[k_star]), r_phi[k_star], 'k*', ms=9, label=f'máximo válido (φ = {np.degrees(H.PHIS[k_star]):.0f}°)')
        ax[2].set(xlabel='Ángulo φ de la normal del plano (°)', ylabel='r de Pearson', title='Correlación por plano')
        ax[2].legend(fontsize=6, loc='upper center', bbox_to_anchor=(0.5, -0.2))
        for a, t in zip(ax, 'abc'):
            a.text(0.0, 1.12, t, transform=a.transAxes, fontweight='bold')
        guardar(fig, 'f4_correlacion')

        # ---- F5: espectro armónico circular frente al nulo ----
        Ks = [i['K'] for i in ind]
        nul = H.nulo(P, R, k0, int(np.median(Ks)), np.random.default_rng(2))
        fig, ax = plt.subplots(figsize=(W * 0.62, 3.0), layout='constrained')
        for m in range(1, 5):
            lo, med, hi = np.percentile(nul[f'fourier_m{m}'], [5, 50, 95])
            ax.fill_between([m - .42, m + .42], lo, hi, color='0.82', lw=0, label='nulo aleatorio 5–95 %' if m == 1 else None)
            ax.plot([m - .42, m + .42], [med, med], color='0.45', lw=0.8)
        jr = np.random.default_rng(3)
        for q, v in enumerate(V):
            for m in range(1, 5):
                y = [i['indices_sim'][f'fourier_m{m}'] for i in ind if i['variante'] == v]
                ax.scatter(m + (q - .5) * .3 + jr.uniform(-.07, .07, len(y)), y, s=16, marker=MK[v], c=COL[v],
                           alpha=0.8, lw=0, label=v if m == 1 else None)
        ax.set(xticks=range(1, 5), xticklabels=[f'm = {m}' for m in range(1, 5)], ylabel='|⟨exp(i·m·θ)⟩| sobre los electrodos del individuo',
               title=f'Amplitud del armónico circular (nulo con K = {int(np.median(Ks))})')
        ax.legend(loc='upper right')
        guardar(fig, 'f5_armonicos')

        # ---- F6: test de giros (sagital) ----
        rg = np.random.default_rng(4)
        p2 = [i['p_rotacion_sagital'] for i in ind if i['variante'] == '2obj']
        rep = [i for i in ind if i['variante'] == '2obj'][int(np.argsort(p2)[len(p2) // 2])]
        Q = P[rep['indices']]
        nrm = np.array([np.cos(H.PHIS[k0]), np.sin(H.PHIS[k0]), 0])
        g = []
        for al in rg.uniform(0, 2 * np.pi, 2000):
            c_, s_ = np.cos(al), np.sin(al)
            g.append(H.chamfer_sagital(Q @ np.array([[c_, -s_, 0], [s_, c_, 0], [0, 0, 1]]).T, nrm))
        fig, ax = plt.subplots(1, 2, figsize=(W, 2.9), layout='constrained', gridspec_kw={'width_ratios': [1.3, 1]})
        ax[0].hist(g, bins=30, color='0.75', edgecolor='white')
        ax[0].axvline(rep['chamfer_sagital_mm'], color=COL['2obj'], lw=2)
        ax[0].set(xlabel='Chamfer al espejo (mm), menor = más simétrico', ylabel='Giros aleatorios',
                  title=f'Individuo representativo ({rep["pliegue"]}, s{rep["semilla"]}): p = {rep["p_rotacion_sagital"]:.2f}')
        ax[0].text(rep['chamfer_sagital_mm'] - 0.4, ax[0].get_ylim()[1] * .9, 'observado ', color=COL['2obj'], fontsize=7, ha='right')
        for q, v in enumerate(V):
            y = np.array([i['p_rotacion_sagital'] for i in ind if i['variante'] == v])
            ax[1].scatter(q + jit.uniform(-.12, .12, len(y)), y, s=20, marker=MK[v], c=COL[v], alpha=0.8, lw=0)
            ax[1].plot([q - .22, q + .22], [np.median(y)] * 2, 'k', lw=1.5)
            ax[1].text(q, 0.235, f'{(y < .05).sum()}/20 con p<0.05', ha='center', fontsize=7)
        ax[1].axhline(0.05, color='0.4', ls='--', lw=0.8)
        ax[1].set(xticks=[0, 1], xticklabels=V, ylim=(-0.01, 0.26), xlim=(-.5, 1.5), ylabel='p empírica (giros)', title='p de los 20 individuos')
        guardar(fig, 'f6_giros')

        # ---- F7: percentiles de todos los índices ----
        ok = {'sagital_mejor_plano': res['sagital_mejor'], 'sagital_max_phi': res['sagital_mejor'],
              'transversal': res['transversal'], 'puntual': res['puntual'], 'rot180': res['rot180']}
        grupos = (('Simetrías', list(ok)), ('Armónicos', [f'fourier_m{m}' for m in range(1, 5)]),
                  ('Descriptores', ['dist_media_corazon', 'desplaz_centroide', 'frac_lado_+normal', 'frac_z>0', 'max_hueco_azimut']))
        claves = [k for _, g_ in grupos for k in g_]
        fig, ax = plt.subplots(figsize=(W, 5.0), layout='constrained')
        ax.axvspan(0.05, 0.95, color='0.9', lw=0, zorder=0)
        jr = np.random.default_rng(5)
        for y, k in enumerate(claves):
            malo = ok.get(k, 0) > TOL
            for q, v in enumerate(V):
                p = [i['percentiles'][k] for i in ind if i['variante'] == v]
                ax.scatter(p, y + (q - .5) * .3 + jr.uniform(-.06, .06, len(p)), s=14, marker=MK[v],
                           c='0.55' if malo else COL[v], alpha=0.8, lw=0, zorder=3)
        ax.set_yticks(range(len(claves)), [TXT[k] + (' †' if ok.get(k, 0) > TOL else '') for k in claves])
        ax.invert_yaxis()
        n0 = 0
        for _, g_ in grupos[:-1]:
            n0 += len(g_)
            ax.axhline(n0 - .5, color='0.5', lw=0.6)
        ax.set(xlabel='Percentil respecto al nulo aleatorio de igual K (banda gris = 5–95 %)', xlim=(-.02, 1.02))
        ax.legend(handles=[Line2D([], [], marker=MK[v], color=COL[v], ls='', label=v) for v in V] +
                  [Line2D([], [], marker='o', color='0.55', ls='', label='† layout poco simétrico (> 25 mm)')],
                  loc='lower center', ncol=3, bbox_to_anchor=(0.5, -0.17))
        guardar(fig, 'f7_percentiles')

    # ---- cifras (macros) y tabla para el informe ----
    cif = {'PhiLayout': f'{np.degrees(H.PHIS[k0]):.0f}', 'PhiEstrella': f'{np.degrees(H.PHIS[k_star]):.0f}',
           'rPhiEstrella': f'{r_phi[k_star]:.2f}', 'rLayout': f'{r_phi[k0]:.2f}', 'rRotCiento': f'{r180:.2f}',
           'EjeDosDos': f'{a2["2obj"]:.0f}', 'EjeDosTres': f'{a2["3obj"]:.0f}', 'Kmin': str(min(Ks)), 'Kmax': str(max(Ks)),
           'ResSag': f'{res["sagital_mejor"]:.0f}', 'ResTrans': f'{res["transversal"]:.0f}', 'ResPunt': f'{res["puntual"]:.0f}',
           'ResRot': f'{res["rot180"]:.0f}',
           'pRotDos': str(sum(i['p_rotacion_sagital'] < .05 for i in ind if i['variante'] == '2obj')),
           'pRotTres': str(sum(i['p_rotacion_sagital'] < .05 for i in ind if i['variante'] == '3obj')),
           'nMdos': str(J['resumen']['fourier_m2']['n_sobre95_2obj']), 'nMuno': str(J['resumen']['fourier_m1']['n_sobre95_2obj']),
           'nMcuatro': str(J['resumen']['fourier_m4']['n_sobre95_2obj']), 'nSagMax': str(J['resumen']['sagital_max_phi']['n_sobre95_2obj']),
           'nSagLay': str(J['resumen']['sagital_mejor_plano']['n_sobre95_2obj']), 'nRotCiento': str(J['resumen']['rot180']['n_sobre95_2obj']),
           'nLado': str(J['resumen']['frac_lado_+normal']['n_bajo5_2obj']), 'nHueco': str(J['resumen']['max_hueco_azimut']['n_sobre95_2obj']),
           'KmaxDos': str(max(i['K'] for i in ind if i['variante'] == '2obj')), 'KminTres': str(min(i['K'] for i in ind if i['variante'] == '3obj')),
           'REmin': f'{min(i["re_ent"] for i in ind):.3f}', 'REmax': f'{max(i["re_ent"] for i in ind):.3f}'}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'cifras_simetria.tex').write_text(''.join(f'\\newcommand{{\\cif{k}}}{{{v}}}\n' for k, v in cif.items()))
    filas = []
    for _, g_ in grupos:
        for k in g_:
            r_ = J['resumen'][k]
            et = re.sub(r'm=(\d)', r'$m=\1$', TXT[k].replace('φ', r'$\varphi$').replace('x → −x', r'$x\to-x$').replace('z>0', r'$z>0$'))
            filas.append(f'{et}{"$^\\dagger$" if ok.get(k, 0) > TOL else ""} & {r_["obs_media_2obj"]:.3f} & {r_["perc_medio_2obj"]:.2f} & '
                         f'{r_["n_bajo5_2obj"]}/{r_["n_sobre95_2obj"]} & {r_["perc_medio_3obj"]:.2f} \\\\')
        filas.append('\\midrule')
    cab = ('\\begin{tabular}{@{}lrrcr@{}}\n\\toprule\n'
           '\u00cdndice & Observado & Perc. 2obj & $n_{<5}/n_{>95}$ & Perc. 3obj \\\\\n\\midrule\n')
    (OUT / 'tabla_resumen.tex').write_text(cab + '\n'.join(filas[:-1]).replace('_', r'\_') + '\n\\bottomrule\n\\end{tabular}\n')
    print({k: v for k, v in cif.items()})


if __name__ == '__main__':
    main()
