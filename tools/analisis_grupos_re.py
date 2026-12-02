"""Estructura de los grupos de individuos con RE casi igual (mesetas) en el hall of fame de NSGA-II.

Uso: uv run --with numpy --with scipy --with matplotlib python -m tools.analisis_grupos_re
Grupo = ventana de RE de entrenamiento de ancho TOL que parte del menor RE libre (no encadena toda la meseta).
Compara: anidamiento, núcleo/flexibles, pares dentro de la meseta frente a pares en la pendiente del frente
(mismo ΔK), geometría del núcleo y de los flexibles, y consistencia entre corridas.
"""
import itertools
import json
import os
import re as _re

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from scipy.spatial.distance import cdist
from scipy.stats import binomtest

from . import analisis_simetria_hof as H
from .figuras_simetria import COL, MK, NO_USADO, SEQ, W, ESTILO, guardar, FIGD
from .visor_hof import hof

TOLS, TOL, MIN_G, KMIN, PEND = (0.0005, 0.001, 0.002), 0.001, 3, 10, 0.01
BINS = ((1, 3), (4, 8), (9, 20), (21, 60))
V = ('2obj', '3obj')
EJEMPLO = ('2obj', 0, 'Control')
METRICAS = ('sagital_max_phi', 'rot180', 'fourier_m2', 'dist_media_corazon', 'max_hueco_azimut', 'frac_lado_+normal')
ETQ = {'sagital_max_phi': 'Especular, máx. φ', 'rot180': 'Rotación 180°', 'fourier_m2': 'Armónico m=2',
       'dist_media_corazon': 'Distancia al corazón', 'max_hueco_azimut': 'Mayor hueco en azimut',
       'frac_lado_+normal': 'Fracción lado +normal'}


def grupos(re, tol, min_g=MIN_G):
    """Ventanas sobre RE ascendente: un grupo admite RE <= (menor RE libre) + tol. Devuelve listas de índices."""
    o, out, i = np.argsort(re), [], 0
    while i < len(o):
        j = i
        while j + 1 < len(o) and re[o[j + 1]] - re[o[i]] <= tol + 1e-12:
            j += 1
        if j - i + 1 >= min_g:
            out.append([int(x) for x in o[i:j + 1]])
        i = j + 1
    return out


def contencion(a, b):
    """Fracción del menor contenida en el mayor."""
    a, b = (a, b) if len(a) <= len(b) else (b, a)
    return len(a & b) / len(a) if a else np.nan


def cargar():
    runs = {}
    for v in V:
        for s in H.SEMILLAS:
            J = json.load(open(H.HIST / f'{v}_s{s}.json'))
            for g in H.PLIEGUES:
                h = sorted(hof(v, J[g]), key=lambda r: r['re_entrenamiento'])
                runs[(v, s, g)] = {'re': np.array([r['re_entrenamiento'] for r in h]), 'K': np.array([r['K'] for r in h]),
                                   'S': [frozenset(r['indices']) for r in h]}
    return runs


def pares(run):
    """Matriz (n_pares, 7): ΔK, Kmin, ΔRE, contención, Jaccard, a, b."""
    K, re, S = run['K'], run['re'], run['S']
    out = []
    for a, b in itertools.combinations(range(len(S)), 2):
        km = min(K[a], K[b])
        inter = len(S[a] & S[b])
        out.append((abs(K[a] - K[b]), km, abs(re[a] - re[b]), inter / km if km else np.nan, inter / len(S[a] | S[b]), a, b))
    return np.array(out, float)


def contraste(run, tol, kmin=KMIN, bins=BINS):
    """Por intervalo de ΔK: media de contención y Jaccard en pares de la misma meseta y en pares de la pendiente."""
    G, P = grupos(run['re'], tol), pares(run)
    gid = -np.ones(len(run['S']), int)
    for k, g in enumerate(G):
        gid[g] = k
    a, b = P[:, 5].astype(int), P[:, 6].astype(int)
    mes = (gid[a] >= 0) & (gid[a] == gid[b]) & (P[:, 1] >= kmin)
    pen = (P[:, 2] > PEND) & (P[:, 1] >= kmin)
    out = {}
    for lo, hi in bins:
        m1, m2 = mes & (P[:, 0] >= lo) & (P[:, 0] <= hi), pen & (P[:, 0] >= lo) & (P[:, 0] <= hi)
        if m1.sum() and m2.sum():
            out[(lo, hi)] = (P[m1, 3].mean(), P[m2, 3].mean(), P[m1, 4].mean(), P[m2, 4].mean(), int(m1.sum()), int(m2.sum()))
    return out


def estructura(run, tol):
    """Lista de grupos con núcleo, flexibles y encadenamiento por K."""
    out = []
    for g in grupos(run['re'], tol):
        g = sorted(g, key=lambda i: run['K'][i])
        S = [run['S'][i] for i in g]
        nucleo, union = frozenset.intersection(*S), frozenset.union(*S)
        cons = [contencion(S[i], S[i + 1]) for i in range(len(S) - 1)]
        out.append({'miembros': g, 'n': len(g), 'K': (int(run['K'][g[0]]), int(run['K'][g[-1]])), 'RE': (float(run['re'][g].min()), float(run['re'][g].max())),
                    'nucleo': nucleo, 'flex': union - nucleo, 'union': union, 'cons': cons,
                    'jac': float(np.mean([len(a & b) / len(a | b) for a, b in itertools.combinations(S, 2)]))})
    return out


def autochequeo():
    re = np.array([.1, .1005, .1008, .2, .2002, .2004, .5])
    assert grupos(re, 0.001) == [[0, 1, 2], [3, 4, 5]], grupos(re, 0.001)
    cadena = [frozenset(range(k)) for k in (10, 11, 12)]
    assert contencion(cadena[0], cadena[2]) == 1.0
    run = {'re': np.array([.3, .3001, .3002, .9]), 'K': np.array([10, 11, 12, 13]), 'S': cadena + [frozenset(range(20, 33))]}
    e = estructura(run, 0.001)
    assert len(e) == 1 and len(e[0]['nucleo']) == 10 and len(e[0]['flex']) == 2 and min(e[0]['cons']) == 1.0


def main():
    autochequeo()
    runs = cargar()
    root = os.environ.get('UTAH2002_DIR', H.BASE / 'Dataset/Utah-2002-05-15')
    P, _, _, _ = H.marco_completo(root)
    R = H.reflexiones(P)
    k0 = int(np.argmin([R[f'phi{k}'][1].mean() for k in range(len(H.PHIS))]))
    H.N_NULO = 500
    rng = np.random.default_rng(0)
    D = cdist(P, P)
    cache = {}

    # --- robustez frente a la tolerancia ---
    rob = {}
    for tol in TOLS:
        for v in V:
            G = [g for k, r in runs.items() if k[0] == v for g in estructura(r, tol)]
            rob[f'{tol}|{v}'] = {'n_grupos': len(G), 'tam_medio': float(np.mean([g['n'] for g in G])),
                                 'cont_consecutiva': float(np.mean([c for g in G for c in g['cons']])),
                                 'jaccard': float(np.mean([g['jac'] for g in G]))}

    # --- análisis principal (TOL) ---
    est = {k: estructura(r, TOL) for k, r in runs.items()}
    res = {}
    for v in V:
        ks = [k for k in runs if k[0] == v]
        G = [g for k in ks for g in est[k]]
        cons = np.array([c for g in G for c in g['cons']])
        res[v] = {'n_runs': len(ks), 'n_runs_con_grupo': sum(bool(est[k]) for k in ks), 'n_grupos': len(G),
                  'tam_medio': float(np.mean([g['n'] for g in G])), 'nucleo_medio': float(np.mean([len(g['nucleo']) for g in G])),
                  'flex_medio': float(np.mean([len(g['flex']) for g in G])), 'cont_consecutiva': float(cons.mean()),
                  'frac_cadena_perfecta': float(np.mean([min(g['cons']) == 1.0 for g in G])),
                  'frac_cont_ge95': float((cons >= 0.95).mean()), 'K_span_medio': float(np.mean([g['K'][1] - g['K'][0] for g in G]))}
        # contraste meseta vs pendiente, por intervalo de ΔK (unidad = corrida)
        cont = {k: contraste(runs[k], TOL) for k in ks}
        res[v]['contraste'] = {}
        for b in BINS:
            filas = np.array([c[b] for c in cont.values() if b in c])
            if len(filas):
                dc, dj = filas[:, 0] - filas[:, 1], filas[:, 2] - filas[:, 3]
                res[v]['contraste'][f'{b[0]}-{b[1]}'] = {
                    'n_runs': len(filas), 'cont_meseta': float(filas[:, 0].mean()), 'cont_pendiente': float(filas[:, 1].mean()),
                    'jac_meseta': float(filas[:, 2].mean()), 'jac_pendiente': float(filas[:, 3].mean()),
                    'runs_cont_mayor': int((dc > 0).sum()), 'p_cont': float(binomtest(int((dc > 0).sum()), len(dc), 0.5).pvalue),
                    'runs_jac_mayor': int((dj > 0).sum()), 'p_jac': float(binomtest(int((dj > 0).sum()), len(dj), 0.5).pvalue)}
        # control por nivel de K: solo pares con Kmin >= 30 y ΔK 1-8 (3obj tiene pares de RE distinto también a K alto)
        c30 = [c[(1, 8)] for c in (contraste(runs[k], TOL, kmin=30, bins=((1, 8),)) for k in ks) if (1, 8) in c]
        if c30:
            c30 = np.array(c30)
            dc, dj = c30[:, 0] - c30[:, 1], c30[:, 2] - c30[:, 3]
            res[v]['control_K30'] = {'n_runs': len(c30), 'cont_meseta': float(c30[:, 0].mean()), 'cont_pendiente': float(c30[:, 1].mean()),
                                     'jac_meseta': float(c30[:, 2].mean()), 'jac_pendiente': float(c30[:, 3].mean()),
                                     'runs_cont_mayor': int((dc > 0).sum()), 'runs_jac_mayor': int((dj > 0).sum()),
                                     'p_cont': float(binomtest(int((dc > 0).sum()), len(dc), 0.5).pvalue), 'p_jac': float(binomtest(int((dj > 0).sum()), len(dj), 0.5).pvalue)}
        # geometría: núcleo vs flexibles, y distancia flexible→núcleo
        porrun, nn = [], []
        for k in ks:
            gs = [g for g in est[k] if len(g['nucleo']) >= 5 and len(g['flex']) >= 5]
            if not gs:
                continue
            fila = {'nucleo': {m: [] for m in METRICAS}, 'flex': {m: [] for m in METRICAS}}
            dn = []
            for g in gs:
                for nom in ('nucleo', 'flex'):
                    idx = sorted(g[nom])
                    M = np.zeros((1, len(P)), bool)
                    M[0, idx] = True
                    obs = H.indices(M, P, R, k0)
                    if len(idx) not in cache:
                        cache[len(idx)] = H.nulo(P, R, k0, len(idx), rng)
                    pc = H.percentiles(obs, cache[len(idx)])
                    for m in METRICAS:
                        fila[nom][m].append(pc[m])
                nuc, fx = sorted(g['nucleo']), sorted(g['flex'])
                resto = np.setdiff1d(np.arange(len(P)), nuc)
                o = D[np.ix_(fx, nuc)].min(1).mean()
                nul = np.array([D[np.ix_(rng.choice(resto, len(fx), replace=False), nuc)].min(1).mean() for _ in range(200)])
                dn.append((o, nul.mean(), float((nul < o).mean())))
            porrun.append({nom: {m: float(np.mean(fila[nom][m])) for m in METRICAS} for nom in ('nucleo', 'flex')})
            nn.append(tuple(np.mean(dn, 0)))
        nn = np.array(nn)
        res[v]['geometria'] = {nom: {m: [float(np.mean([r[nom][m] for r in porrun])), float(np.std([r[nom][m] for r in porrun]))] for m in METRICAS}
                               for nom in ('nucleo', 'flex')}
        res[v]['geometria']['n_runs'] = len(porrun)
        res[v]['nn'] = {'obs_mm': float(nn[:, 0].mean()), 'nulo_mm': float(nn[:, 1].mean()), 'perc_medio': float(nn[:, 2].mean()),
                        'runs_mas_cerca': int((nn[:, 0] < nn[:, 1]).sum()), 'n_runs': len(nn), 'pares': nn[:, :2].tolist()}
        # consistencia entre corridas: núcleo de la meseta principal
        nuc = {}
        for k in ks:
            if est[k]:
                g = max(est[k], key=lambda g: (g['n'], -g['RE'][0]))
                nuc[k] = g['nucleo']
        mis, dif = [], []
        for (k1, n1), (k2, n2) in itertools.combinations(nuc.items(), 2):
            j = len(n1 & n2) / len(n1 | n2)
            if k1[2] == k2[2]:
                mis.append(j)
            else:
                dif.append(j)
        res[v]['entre_corridas'] = {'jaccard_mismo_pliegue': float(np.mean(mis)), 'jaccard_otro_pliegue': float(np.mean(dif)),
                                    'n_nucleos': len(nuc), 'nucleo_medio': float(np.mean([len(x) for x in nuc.values()]))}
        f = np.zeros(len(P))
        for n_ in nuc.values():
            f[sorted(n_)] += 1 / len(nuc)
        res[v]['frecuencia_nucleo'] = [round(float(x), 3) for x in f]

    (H.RES / 'grupos_re.json').write_text(json.dumps({'tolerancia': TOL, 'robustez': rob, 'resultados': res}, indent=1) + '\n', encoding='utf-8')
    print(json.dumps({v: {k: x for k, x in res[v].items() if k not in ('frecuencia_nucleo', 'contraste', 'geometria', 'nn', 'entre_corridas')} for v in V}, indent=1))

    # ---------------- figuras ----------------
    th, z = np.degrees(np.arctan2(P[:, 1], P[:, 0])), P[:, 2]
    r0 = runs[EJEMPLO]
    g0 = max(est[EJEMPLO], key=lambda g: g['n'])
    with plt.style.context(str(ESTILO)):
        plt.rcParams.update({'font.size': 8, 'axes.titlesize': 8, 'savefig.bbox': 'tight'})

        # F8: matriz individuos × electrodos, filas por K
        orden = np.argsort(r0['K'])
        M = np.zeros((len(orden), len(P)), bool)
        for f, i in enumerate(orden):
            M[f, sorted(r0['S'][i])] = True
        col = np.argsort(-M.sum(0), kind='stable')
        gid = -np.ones(len(orden), int)
        pos = {i: f for f, i in enumerate(orden)}
        for q, g in enumerate(est[EJEMPLO]):
            for i in g['miembros']:
                gid[pos[i]] = q
        fig, ax = plt.subplots(1, 3, figsize=(W, 5.0), layout='constrained', gridspec_kw={'width_ratios': [0.05, 1, 0.32]}, sharey=True)
        ax[1].imshow(M[:, col], aspect='auto', cmap=matplotlib.colors.ListedColormap(['white', COL['2obj']]), interpolation='nearest')
        ax[0].imshow(np.where(gid >= 0, 1 + gid % 2, 0)[:, None], aspect='auto', cmap=matplotlib.colors.ListedColormap(['white', '#E69F00', '#56B4E9']), interpolation='nearest')
        ax[0].set(xticks=[], ylabel='Individuos del HoF por K creciente (fila = individuo)')
        ax[0].set_yticks(range(0, len(orden), 5), [str(r0['K'][orden[i]]) for i in range(0, len(orden), 5)])
        ax[1].set(xlabel='Electrodos, ordenados por frecuencia de uso en este HoF', title=f'{EJEMPLO[0]}, semilla {EJEMPLO[1]}, prueba {EJEMPLO[2]}: azul = elegido')
        ax[1].tick_params(labelleft=False)
        ax[2].plot(r0['re'][orden], range(len(orden)), color='k', lw=1)
        for q, g in enumerate(est[EJEMPLO]):
            ys = [pos[i] for i in g['miembros']]
            ax[2].plot(r0['re'][orden][ys], ys, lw=3, color=['#E69F00', '#56B4E9'][q % 2])
        ax[2].set(xlabel='RE de entrenamiento', title='Mesetas (color)')
        ax[0].set_title('K / grupo', fontsize=7)
        guardar(fig, 'f8_matriz_hof')

        # F9: meseta vs pendiente por ΔK
        fig, ax = plt.subplots(1, 2, figsize=(W, 3.0), layout='constrained')
        for a, (nom, ia) in zip(ax, (('Contención del menor en el mayor', ('cont_meseta', 'cont_pendiente')), ('Jaccard', ('jac_meseta', 'jac_pendiente')))):
            for v in V:
                c = res[v]['contraste']
                xs = [i for i, b in enumerate(BINS) if f'{b[0]}-{b[1]}' in c]
                for key, ls, mf in ((ia[0], '-', COL[v]), (ia[1], '--', 'white')):
                    a.plot(xs, [c[f'{BINS[i][0]}-{BINS[i][1]}'][key] for i in xs], ls=ls, marker=MK[v], color=COL[v], mfc=mf, ms=5)
            a.set(xticks=range(len(BINS)), xticklabels=[f'{b[0]}–{b[1]}' for b in BINS], xlabel='Diferencia de K entre los dos individuos', ylabel=nom, ylim=(0, 1.02))
        ax[1].legend(handles=[Line2D([], [], color='k', ls='-', marker='o', label='misma meseta (RE ≈ igual)'),
                              Line2D([], [], color='k', ls='--', marker='o', mfc='white', label='pendiente (ΔRE > 0.01)'),
                              Line2D([], [], color=COL['2obj'], marker='o', ls='', label='2obj'), Line2D([], [], color=COL['3obj'], marker='s', ls='', label='3obj')],
                     fontsize=6.5, loc='lower left')
        guardar(fig, 'f9_meseta_pendiente')

        # F10: núcleo / flexibles / ausentes y consistencia entre corridas
        fig, ax = plt.subplots(1, 3, figsize=(W, 3.5), sharey=True, layout='constrained')
        nu, fx = sorted(g0['nucleo']), sorted(g0['flex'])
        ab = np.setdiff1d(np.arange(len(P)), nu + fx)
        ax[0].scatter(th[ab], z[ab], s=12, c=NO_USADO, lw=0)
        ax[0].scatter(th[fx], z[fx], s=26, c='#E69F00', edgecolors='k', linewidths=0.3, marker='^')
        ax[0].scatter(th[nu], z[nu], s=30, c=COL['2obj'], edgecolors='k', linewidths=0.3)
        ax[0].set(title=f'Ejemplo: meseta de {g0["n"]} individuos\nK {g0["K"][0]}–{g0["K"][1]}, RE {g0["RE"][0]:.3f}–{g0["RE"][1]:.3f}', ylabel='z (mm)')
        ax[0].legend(handles=[Line2D([], [], marker='o', color=COL['2obj'], ls='', label=f'núcleo ({len(nu)})'),
                              Line2D([], [], marker='^', color='#E69F00', ls='', label=f'flexibles ({len(fx)})'),
                              Line2D([], [], marker='o', color=NO_USADO, ls='', label=f'ausentes ({len(ab)})')], fontsize=6.5, loc='lower left', frameon=True)
        for a, v in zip(ax[1:], V):
            f = np.array(res[v]['frecuencia_nucleo'])
            a.scatter(th[f == 0], z[f == 0], s=12, c=NO_USADO, lw=0)
            sc = a.scatter(th[f > 0], z[f > 0], s=30, c=f[f > 0], cmap=SEQ, vmin=0, vmax=1, edgecolors='k', linewidths=0.3)
            a.set(title=f'Núcleo de la meseta principal\n{v}, 20 corridas')
        fig.colorbar(sc, ax=ax[2], label='Frecuencia en los núcleos', shrink=0.85)
        for a in ax:
            a.set(xlim=(-190, 190), xticks=[-180, -90, 0, 90, 180], xlabel='Azimut (°)')
        guardar(fig, 'f10_nucleo_flexibles')

        # F11: percentiles de núcleo y flexibles; distancia flexible→núcleo
        fig, ax = plt.subplots(1, 2, figsize=(W, 3.3), layout='constrained', gridspec_kw={'width_ratios': [1.5, 1]})
        for q, v in enumerate(V):
            for j, nom in enumerate(('nucleo', 'flex')):
                y = [len(METRICAS) - 1 - i + (q - .5) * .28 + (j - .5) * .12 for i in range(len(METRICAS))]
                mu = [res[v]['geometria'][nom][m][0] for m in METRICAS]
                ax[0].scatter(mu, y, s=26, marker=MK[v], c=COL[v] if nom == 'nucleo' else 'white', edgecolors=COL[v], lw=1.2, zorder=3)
        ax[0].axvspan(0.05, 0.95, color='0.9', lw=0, zorder=0)
        ax[0].set_yticks(range(len(METRICAS)), [ETQ[m] for m in METRICAS][::-1])
        ax[0].set(xlabel='Percentil medio frente al nulo aleatorio', xlim=(-.02, 1.02))
        ax[0].legend(handles=[Line2D([], [], marker='o', color='k', ls='', label='núcleo'), Line2D([], [], marker='o', color='k', mfc='white', ls='', label='flexibles'),
                              Line2D([], [], marker='o', color=COL['2obj'], ls='', label='2obj'), Line2D([], [], marker='s', color=COL['3obj'], ls='', label='3obj')],
                     fontsize=6.5, loc='lower center', ncol=2, bbox_to_anchor=(0.5, -0.38))
        for v in V:
            pr = np.array(res[v]['nn']['pares'])
            ax[1].scatter(pr[:, 1], pr[:, 0], s=18, marker=MK[v], c=COL[v], alpha=0.8, lw=0)
        lim = [min(ax[1].get_xlim()[0], ax[1].get_ylim()[0]), max(ax[1].get_xlim()[1], ax[1].get_ylim()[1])]
        ax[1].plot(lim, lim, color='0.4', lw=0.8)
        ax[1].set(xlabel='Distancia al núcleo, electrodos al azar (mm)', ylabel='Distancia al núcleo, flexibles (mm)', title='Bajo la diagonal: flexibles más cerca')
        guardar(fig, 'f11_geometria_grupos')

    # ---------------- cifras y tabla para el informe ----------------
    cif = {}
    for v, t in zip(V, ('Dos', 'Tres')):
        r = res[v]
        cif.update({f'gGrupos{t}': r['n_grupos'], f'gRuns{t}': r['n_runs_con_grupo'], f'gTam{t}': f'{r["tam_medio"]:.1f}',
                    f'gNucleo{t}': f'{r["nucleo_medio"]:.0f}', f'gFlex{t}': f'{r["flex_medio"]:.0f}', f'gCont{t}': f'{r["cont_consecutiva"]:.2f}',
                    f'gPerf{t}': f'{100 * r["frac_cadena_perfecta"]:.0f}', f'gSpan{t}': f'{r["K_span_medio"]:.0f}',
                    f'gNNobs{t}': f'{r["nn"]["obs_mm"]:.0f}', f'gNNnul{t}': f'{r["nn"]["nulo_mm"]:.0f}', f'gNNruns{t}': r['nn']['runs_mas_cerca'],
                    f'gNNn{t}': r['nn']['n_runs'], f'gJmis{t}': f'{r["entre_corridas"]["jaccard_mismo_pliegue"]:.2f}',
                    f'gJotro{t}': f'{r["entre_corridas"]["jaccard_otro_pliegue"]:.2f}', f'gNucMed{t}': f'{r["entre_corridas"]["nucleo_medio"]:.0f}'})
        for b in BINS:
            c = r['contraste'].get(f'{b[0]}-{b[1]}')
            if c:
                nb = {1: 'A', 4: 'B', 9: 'C', 21: 'D'}[b[0]]
                cif.update({f'gCm{nb}{t}': f'{c["cont_meseta"]:.2f}', f'gCp{nb}{t}': f'{c["cont_pendiente"]:.2f}',
                            f'gJm{nb}{t}': f'{c["jac_meseta"]:.2f}', f'gJp{nb}{t}': f'{c["jac_pendiente"]:.2f}',
                            f'gRc{nb}{t}': f'{c["runs_cont_mayor"]}/{c["n_runs"]}', f'gRj{nb}{t}': f'{c["runs_jac_mayor"]}/{c["n_runs"]}'})
        for m, tag in (('sagital_max_phi', 'Sag'), ('fourier_m2', 'Mdos'), ('dist_media_corazon', 'Dist'), ('rot180', 'Rot'), ('frac_lado_+normal', 'Lado')):
            for nom, tn in (('nucleo', 'N'), ('flex', 'F')):
                cif[f'g{tag}{tn}{t}'] = f'{r["geometria"][nom][m][0]:.2f}'
    for v, t in zip(V, ('Dos', 'Tres')):
        k = res[v]['entre_corridas']['nucleo_medio']
        e = k * k / len(P)
        cif[f'gJrand{t}'] = f'{e / (2 * k - e):.2f}'  # Jaccard esperado de dos subconjuntos aleatorios del tamaño medio del núcleo
    (H.BASE / 'docs/informe_simetria/cifras_grupos.tex').write_text(''.join(f'\\newcommand{{\\{k}}}{{{v}}}\n' for k, v in cif.items()))
    filas = [f'{tol:g} & {v} & {rob[f"{tol}|{v}"]["n_grupos"]} & {rob[f"{tol}|{v}"]["tam_medio"]:.1f} & {rob[f"{tol}|{v}"]["cont_consecutiva"]:.2f} & {rob[f"{tol}|{v}"]["jaccard"]:.2f} \\\\'
             for tol in TOLS for v in V]
    (H.BASE / 'docs/informe_simetria/tabla_grupos_tol.tex').write_text(
        '\\begin{tabular}{@{}rlrrrr@{}}\n\\toprule\nAncho $\\Delta$RE & Variante & Grupos & Tamaño medio & Contención consecutiva & Jaccard\\\\\n\\midrule\n'
        + '\n'.join(filas) + '\n\\bottomrule\n\\end{tabular}\n')


if __name__ == '__main__':
    main()
