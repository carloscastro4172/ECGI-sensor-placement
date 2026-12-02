"""Simetría geométrica de los individuos de menor RE del hall of fame (NSGA-II, Utah-2002).

Uso: uv run --with numpy --with scipy --with matplotlib python -m tools.analisis_simetria_hof
Marco: origen en el centroide de la jaula, z = eje largo de la jaula (PCA). Cada índice se compara con un
nulo de subconjuntos aleatorios del mismo K sobre los mismos 192 electrodos, así se descuenta la asimetría
propia del layout. Percentil = fracción del nulo por debajo del valor observado.
"""
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import cKDTree

from .utah2002_io import load_geometria

BASE = Path(__file__).resolve().parents[1]
RES = BASE / 'docs/resultados'
HIST, FIG = RES / 'nsga2_historia', RES / 'figuras'
PLIEGUES, SEMILLAS = ('Control', 'I1', 'I2', 'I3'), range(5)
PHIS = np.deg2rad(np.arange(0, 180, 5))
N_NULO = 2000


def marco_completo(root):
    """(tanque, jaula, caras del tanque, caras de la jaula) en el marco del corazón; caras 0-based (n,3)."""
    g = load_geometria(root)
    T, C = np.asarray(g['tank_192']['pts'], float), np.asarray(g['cage']['node'], float)
    if T.shape[0] == 3:
        T = T.T
    if C.shape[0] == 3:
        C = C.T
    c = C.mean(0)
    _, v = np.linalg.eigh(np.cov((C - c).T))
    e3 = v[:, -1] * np.sign(v[2, -1] or 1)  # eje largo, apuntando a +z
    e1 = np.array([1.0, 0, 0]) - e3[0] * e3
    e1 /= np.linalg.norm(e1)
    Rm = np.stack([e1, np.cross(e3, e1), e3], 1)
    caras = lambda f: (np.asarray(f, int).T if np.asarray(f).shape[0] == 3 else np.asarray(f, int)) - 1  # noqa: E731
    return (T - c) @ Rm, (C - c) @ Rm, caras(g['tank_192']['fac']), caras(g['cage']['face'])


def marco(root):
    T, _, _, _ = marco_completo(root)
    return T, None


def pareja(P, refl):
    """Vecino más cercano de la imagen de cada electrodo, y la distancia (residuo de simetría del layout)."""
    d, j = cKDTree(P).query(refl(P))
    return j, d


def reflexiones(P):
    """{nombre: índice de pareja}. 'sagital_phi' = un plano por ángulo (contienen el eje z)."""
    R = {}
    for k, phi in enumerate(PHIS):
        n = np.array([np.cos(phi), np.sin(phi), 0])
        R[f'phi{k}'] = pareja(P, lambda Q, n=n: Q - 2 * (Q @ n)[:, None] * n)
    R['transversal'] = pareja(P, lambda Q: Q * [1, 1, -1])
    R['puntual'] = pareja(P, lambda Q: -Q)
    R['rot180'] = pareja(P, lambda Q: Q * [-1, -1, 1])
    return R


def indices(M, P, R, k_phi):
    """M: (n,192) bool, uno por conjunto. Devuelve dict de vectores (n,) con todos los índices."""
    K = M.sum(1)
    esp = lambda j: (M & M[:, j]).sum(1) / K  # noqa: E731
    sag = np.stack([esp(R[f'phi{k}'][0]) for k in range(len(PHIS))])  # (φ, n)
    th = np.arctan2(P[:, 1], P[:, 0])
    out = {'sagital_mejor_plano': sag[k_phi], 'sagital_max_phi': sag.max(0),
           'transversal': esp(R['transversal'][0]), 'puntual': esp(R['puntual'][0]), 'rot180': esp(R['rot180'][0])}
    for m in range(1, 5):
        out[f'fourier_m{m}'] = np.abs(M @ np.exp(1j * m * th)) / K
    cnt = M.astype(float)
    out['dist_media_corazon'] = (cnt @ np.linalg.norm(P, axis=1)) / K
    out['desplaz_centroide'] = np.linalg.norm(cnt @ P / K[:, None], axis=1)
    nrm = np.array([np.cos(PHIS[k_phi]), np.sin(PHIS[k_phi]), 0])
    out['frac_lado_+normal'] = (M & ((P @ nrm) > 0)).sum(1) / K
    out['frac_z>0'] = (M & (P[:, 2] > 0)).sum(1) / K
    gap = np.empty(len(M))
    for i, m in enumerate(M):
        a = np.sort(th[m])
        gap[i] = np.max(np.diff(np.r_[a, a[0] + 2 * np.pi])) if len(a) else 2 * np.pi
    out['max_hueco_azimut'] = gap
    return out


def nulo(P, R, k_phi, K, rng):
    M = np.zeros((N_NULO, len(P)), bool)
    for i in range(N_NULO):
        M[i, rng.choice(len(P), K, replace=False)] = True
    return indices(M, P, R, k_phi)


def percentiles(obs, nul):
    return {k: float((nul[k] < obs[k][0]).mean() + 0.5 * (nul[k] == obs[k][0]).mean()) for k in obs}


def chamfer_sagital(Q, n):
    """Distancia media (mm) de la imagen especular de cada punto de Q al punto más cercano de Q, plano de normal n."""
    return cKDTree(Q).query(Q - 2 * (Q @ n)[:, None] * n)[0].mean()


def test_rotacion(P, S, k_phi, rng, n=500):
    """Simetría sagital sin el sesgo de agrupamiento: se compara el conjunto con sí mismo girado un ángulo aleatorio
    alrededor del eje z (misma forma, distinta orientación respecto al plano). Chamfer menor = más simétrico.
    Devuelve (chamfer observado en el plano del layout, p empírica = fracción de giros igual o más simétricos)."""
    Q = P[S]
    nrm = np.array([np.cos(PHIS[k_phi]), np.sin(PHIS[k_phi]), 0])
    obs = chamfer_sagital(Q, nrm)
    g = np.empty(n)
    for i, a in enumerate(rng.uniform(0, 2 * np.pi, n)):
        c, s_ = np.cos(a), np.sin(a)
        g[i] = chamfer_sagital(Q @ np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1]]).T, nrm)
    return float(obs), float((g <= obs).mean())


def seleccionar():
    """Individuo de menor RE de entrenamiento por (variante, semilla, pliegue)."""
    out = []
    for v in ('2obj', '3obj'):
        for s in SEMILLAS:
            J = json.load(open(HIST / f'{v}_s{s}.json'))
            for g in PLIEGUES:
                r = min(J[g], key=lambda r: r['re_entrenamiento'])
                out.append({'variante': v, 'semilla': s, 'pliegue': g, 'K': r['K'], 're_ent': r['re_entrenamiento'],
                            're_prueba': r['re_prueba'], 'indices': r['indices']})
    return out


def autochequeo():
    rng = np.random.default_rng(0)
    A = rng.normal(size=(96, 3)) * [30, 30, 20]  # layout simétrico en el plano x=0 (φ=0 ⇒ n=(1,0,0))
    P = np.concatenate([A, A * [-1, 1, 1]])
    R = reflexiones(P)
    k = int(np.argmin([R[f'phi{k}'][1].mean() for k in range(len(PHIS))]))
    assert k == 0, k  # recupera el plano verdadero
    j = R['phi0'][0]
    S = rng.choice(96, 20, replace=False)
    sim = np.zeros((1, 192), bool); sim[0, S] = sim[0, S + 96] = True  # conjunto simétrico por construcción
    assert indices(sim, P, R, 0)['sagital_mejor_plano'][0] > 0.99
    alea = np.zeros((1, 192), bool); alea[0, rng.choice(192, 40, replace=False)] = True
    nul = nulo(P, R, 0, 40, rng)
    assert 0.001 < percentiles(indices(alea, P, R, 0), nul)['sagital_mejor_plano'] < 0.999


def figuras(P, sel, pcts, R, k_phi):
    FIG.mkdir(parents=True, exist_ok=True)
    th, z = np.degrees(np.arctan2(P[:, 1], P[:, 0])), P[:, 2]
    fig, ax = plt.subplots(1, 4, figsize=(16, 3.8), sharey=True)
    for a, g in zip(ax, PLIEGUES):
        a.scatter(th, z, c='0.8', s=10)
        for s in SEMILLAS:
            r = next(r for r in sel if r['variante'] == '2obj' and r['pliegue'] == g and r['semilla'] == s)
            a.scatter(th[r['indices']], z[r['indices']], s=14, alpha=0.5)
        a.set(title=f'prueba {g}', xlabel='azimut (°)')
    ax[0].set_ylabel('z (eje del corazón)')
    fig.savefig(FIG / 'sim_desenrollado.png', dpi=200, bbox_inches='tight'); plt.close(fig)

    frec = np.zeros(len(P))
    s2 = [r for r in sel if r['variante'] == '2obj']
    for r in s2:
        frec[r['indices']] += 1 / len(s2)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    sc = ax.scatter(th, z, c=frec, cmap='viridis', s=40); fig.colorbar(sc, label='frecuencia en los 20 conjuntos')
    ax.set(xlabel='azimut (°)', ylabel='z', title='Consenso de electrodos (2obj)')
    fig.savefig(FIG / 'sim_consenso.png', dpi=200, bbox_inches='tight'); plt.close(fig)

    claves = list(next(iter(pcts.values())).keys())
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.axhspan(0.05, 0.95, color='0.9', label='banda 5–95 % del nulo')
    for i, v in enumerate(('2obj', '3obj')):
        datos = [[p[k] for r, p in zip(sel, pcts.values()) if r['variante'] == v] for k in claves]
        ax.boxplot(datos, positions=np.arange(len(claves)) + (i - 0.5) * 0.35, widths=0.3,
                   patch_artist=True, boxprops={'facecolor': ['#0072B2', '#D55E00'][i], 'alpha': 0.6},
                   medianprops={'color': 'k'}, manage_ticks=False)
    ax.set_xticks(range(len(claves)), claves, rotation=60, ha='right')
    ax.set(ylabel='percentil vs nulo', title='Índices del individuo de menor RE (azul 2obj, naranja 3obj)')
    ax.legend(loc='upper right')
    fig.savefig(FIG / 'sim_percentiles.png', dpi=200, bbox_inches='tight'); plt.close(fig)


def main():
    autochequeo()
    root = os.environ.get('UTAH2002_DIR', BASE / 'Dataset/Utah-2002-05-15')
    P, _ = marco(root)
    R = reflexiones(P)
    res_phi = np.array([R[f'phi{k}'][1].mean() for k in range(len(PHIS))])
    k_phi = int(np.argmin(res_phi))
    print(f'plano sagital del layout: φ={np.degrees(PHIS[k_phi]):.0f}° (residuo medio {res_phi[k_phi]:.1f} mm; '
          f'peor {res_phi.max():.1f}); transversal {R["transversal"][1].mean():.1f}; puntual {R["puntual"][1].mean():.1f}')
    sel = seleccionar()
    rng = np.random.default_rng(0)
    cache, pcts, obs_all = {}, {}, []
    for i, r in enumerate(sel):
        M = np.zeros((1, len(P)), bool); M[0, r['indices']] = True
        obs = indices(M, P, R, k_phi)
        if r['K'] not in cache:
            cache[r['K']] = nulo(P, R, k_phi, r['K'], rng)
        pcts[i] = percentiles(obs, cache[r['K']])
        r['chamfer_sagital_mm'], r['p_rotacion_sagital'] = test_rotacion(P, r['indices'], k_phi, rng)
        obs_all.append({k: float(v[0]) for k, v in obs.items()})
    claves = list(pcts[0])
    print(f'{"índice":22s} {"obs 2obj":>9s} {"perc.med 2obj":>14s} {"perc.med 3obj":>14s} {"#<5%/#>95% (2obj)":>20s}')
    resumen = {}
    for k in claves:
        p2 = np.array([pcts[i][k] for i, r in enumerate(sel) if r['variante'] == '2obj'])
        p3 = np.array([pcts[i][k] for i, r in enumerate(sel) if r['variante'] == '3obj'])
        o2 = np.mean([obs_all[i][k] for i, r in enumerate(sel) if r['variante'] == '2obj'])
        resumen[k] = {'obs_media_2obj': float(o2), 'perc_medio_2obj': float(p2.mean()), 'perc_medio_3obj': float(p3.mean()),
                      'n_bajo5_2obj': int((p2 < .05).sum()), 'n_sobre95_2obj': int((p2 > .95).sum())}
        print(f'{k:22s} {o2:9.3f} {p2.mean():14.2f} {p3.mean():14.2f} {(p2 < .05).sum():>9d}/{(p2 > .95).sum():<9d}')
    for v in ('2obj', '3obj'):
        c = [r for r in sel if r['variante'] == v]
        print(f'{v}: sagital vs giros aleatorios: chamfer medio {np.mean([r["chamfer_sagital_mm"] for r in c]):.1f} mm, '
              f'p medio {np.mean([r["p_rotacion_sagital"] for r in c]):.2f}, p<0.05 en {sum(r["p_rotacion_sagital"] < .05 for r in c)}/{len(c)}')
    out = {'plano_sagital_phi_deg': float(np.degrees(PHIS[k_phi])), 'residuo_layout_mm': {
        'sagital_mejor': float(res_phi[k_phi]), 'transversal': float(R['transversal'][1].mean()),
        'puntual': float(R['puntual'][1].mean()), 'rot180': float(R['rot180'][1].mean())},
        'resumen': resumen, 'individuos': [{**{k: v for k, v in r.items() if k != 'indices'}, 'indices': r['indices'],
                                            'indices_sim': obs_all[i], 'percentiles': pcts[i]} for i, r in enumerate(sel)]}
    (RES / 'simetria_hof.json').write_text(json.dumps(out, indent=1) + '\n', encoding='utf-8')
    figuras(P, sel, pcts, R, k_phi)


if __name__ == '__main__':
    main()
