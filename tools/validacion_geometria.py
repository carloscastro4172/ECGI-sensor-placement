"""Validación post hoc: OPENBLAS_NUM_THREADS=1 python -m tools.validacion_geometria."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.sparse import lil_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import ConvexHull, distance

from .correr_tikhonov_ponderado import area_vertices, distancias_a_vertices, malla_torso
from .geometria_electrodos import metricas_desde_malla
from .utah2002_protocolo import geometria_electrodos, seleccion

BASE = Path(__file__).resolve().parents[1]
ROOT = BASE / 'Dataset/Utah-2002-05-15'
OUT = BASE / 'docs/resultados/geometria/validacion'
FOLDS = ('Control', 'I1', 'I2', 'I3')
KS = (16, 32, 64)
METHODS = ('aleatorio', 'voronoi', 'dopt', 'hibrido', 'nsga2')
PRIMARY = ('cobertura_media', 'fill_distance', 'distancia_forma')
BETTER_HIGH = {'separacion_minima', 'vecino_medio', 'volumen_relativo', 'cobertura_radio'}


def distancia_forma(puntos, referencia):
    def normalizada(p):
        c = np.cov(p, rowvar=False)
        return c / np.trace(c)
    return float(np.linalg.norm(normalizada(puntos) - normalizada(referencia)))


def clasificar(intervalos):
    if any(lo > 1.1 for lo, hi in intervalos):
        return 'no comparable'
    if all(lo >= .9 and hi <= 1.1 for lo, hi in intervalos):
        return 'comparable'
    return 'indeterminado'


def elegir_frente(X, historia, k):
    sizes = X.sum(axis=1)
    if len(np.unique(sizes)) != len(sizes):
        raise ValueError('No se pueden asociar objetivos por K: K repetido en el frente')
    f = historia[-1]
    candidatos = []
    for i in np.flatnonzero(sizes <= k):
        valores = f[f[:, 1] == sizes[i], 0]
        if not len(valores):
            raise ValueError('K del frente ausente en la población final')
        candidatos.append((float(valores.min()), i))
    re, i = min(candidatos)
    return np.flatnonzero(X[i]), re


def grafo_independiente(V, F):
    g = lil_matrix((len(V), len(V)))
    for a, b, c in F:
        for i, j in ((a, b), (b, c), (c, a)):
            g[i, j] = g[j, i] = np.linalg.norm(V[i] - V[j])
    return g.tocsr()


def medidas(S, dv, D, areas, V, idx, volumen, pares, radio):
    out = metricas_desde_malla(S, dv, D, areas, V, idx, volumen, pares)
    out['distancia_forma'] = distancia_forma(V[idx[S]], V[idx])
    out['cobertura_radio'] = float(np.mean(dv[S].min(axis=0) <= radio))
    return out


def escribir_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def csv_escribir(path, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    V, F = malla_torso(ROOT)
    geo = geometria_electrodos(ROOT)
    D, idx = geo['D'], geo['idx']
    dv = distancias_a_vertices(V, F, idx)
    all_dist = dijkstra(grafo_independiente(V, F), directed=False)
    diametro = float(all_dist.max())
    areas, volumen = area_vertices(V, F), ConvexHull(V).volume
    pares = D[np.triu_indices(len(idx), 1)]
    r = .1 * diametro
    def m(S):
        return medidas(np.asarray(S, dtype=int), dv, D, areas, V, idx, volumen, pares, r)

    old = json.loads((BASE / 'docs/resultados/geometria/manifiesto.json').read_text())['subconjuntos']
    pilot = json.loads((BASE / 'docs/resultados/nsga2_piloto.json').read_text())['pliegues']
    refs = {(e['metodo'], e['K'], e['pliegue'], e['semilla']): e['indices'] for e in old}
    deterministas = {name: seleccion(geo, name, 32, 0)[0] for name in ('voronoi', 'dopt', 'hibrido')}
    rep = {name: np.array_equal(s, refs[(name, 32, 'geom', 0)]) for name, s in deterministas.items()}
    nsga = {}
    re_diffs = []
    nsga_ok = True
    for seed in range(5):
        with np.load(BASE / f'docs/resultados/nsga2_historia/2obj_s{seed}.npz') as z:
            for fold in FOLDS:
                for k in KS:
                    S, re = elegir_frente(z['X_' + fold], z['F_' + fold], k)
                    nsga[(seed, fold, k)] = S
                    if seed == 0:
                        target = min((x for x in pilot[fold]['frente'] if x['K'] <= k), key=lambda x: x['re_entrenamiento'])
                        re_diffs.append(abs(re - target['re_entrenamiento']))
                        nsga_ok &= (np.array_equal(S, target['indices']) and np.array_equal(S, refs[('nsga2', k, fold, 0)]) and np.isclose(re, target['re_entrenamiento'], atol=1e-12, rtol=1e-12))
    allfill = float(all_dist.min(axis=0).max())
    form = distancia_forma(V[idx], V[idx])
    fill = float(dv.min(axis=0).max())
    independent = float(all_dist[idx].min(axis=0).max())
    perm = np.random.default_rng(2026).permutation(len(idx))
    inv = np.argsort(perm)
    selected = deterministas['hibrido']
    original = m(selected)
    renamed = medidas(inv[selected], dv[perm], D[np.ix_(perm, perm)], areas, V, idx[perm], volumen, pares, r)
    differences = {key: abs(original[key] - renamed[key]) for key in original}
    rng_sets = [seleccion(geo, 'aleatorio', 32, seed)[0] for seed in range(20)]
    random = [m(s) for s in rng_sets]
    cluster = np.argsort(D[0], kind='stable')[:32]
    cm, vm = m(cluster), m(deterministas['voronoi'])
    random_mean = {key: float(np.mean([x[key] for x in random])) for key in original}
    controls = {
        'caso_trivial': {'pasa': bool(allfill == 0 and form == 0 and np.isclose(fill, independent, atol=1e-10) and abs(fill - 206.22) < .005), 'fill_771_mm': allfill, 'forma_192': form, 'fill_192_mm': fill, 'fill_192_dijkstra_independiente_mm': independent},
        'invariancia_etiqueta': {'pasa': bool(max(differences.values()) < 1e-10), 'diferencias_absolutas': differences, 'semilla': 2026},
        'reproducibilidad': {'pasa': bool(all(rep.values()) and nsga_ok), 'deterministas_k32': rep, 'nsga2_12_selecciones': bool(nsga_ok), 'diferencia_maxima_re': max(re_diffs), 'lambda0': geo['lambda0']},
        'negativo_agrupado': {'pasa': bool(cm['cobertura_media'] > random_mean['cobertura_media'] and cm['cobertura_radio'] < random_mean['cobertura_radio']), 'distancia_media_agrupado_mm': cm['cobertura_media'], 'distancia_media_aleatorio_mm': random_mean['cobertura_media'], 'cobertura_radio_agrupado': cm['cobertura_radio'], 'cobertura_radio_aleatorio': random_mean['cobertura_radio'], 'radio_mm': r},
        'positivo_voronoi': {'pasa': bool(vm['fill_distance'] < random_mean['fill_distance']), 'fill_voronoi_mm': vm['fill_distance'], 'fill_aleatorio_mm': random_mean['fill_distance']},
        'control_original_sustituido': {'pasa': False, 'detalle': 'vecino medio híbrido K=32 fuera del rango aleatorio; Dijkstra independiente confirmó la métrica', 'hibrido_mm': 60.99495132697258, 'aleatorio_min_mm': 40.664157858145764, 'aleatorio_max_mm': 56.66858594651566},
        'diametro_geodesico_mm': diametro,
    }
    escribir_json(OUT / 'verificacion.json', controls)
    if not all(controls[key]['pasa'] for key in ('caso_trivial', 'invariancia_etiqueta', 'reproducibilidad', 'negativo_agrupado', 'positivo_voronoi')):
        raise SystemExit('Control de validez fallido; ver verificacion.json')

    euclid = distance.cdist(V[idx], V)
    units, selections = [], []
    for k in KS:
        for method in METHODS:
            cases = [(seed, fold, nsga[(seed, fold, k)]) for seed in range(5) for fold in FOLDS] if method == 'nsga2' else [(seed, 'geom', seleccion(geo, method, k, seed)[0]) for seed in (range(20) if method == 'aleatorio' else (0,))]
            for seed, fold, S in cases:
                measures = m(S)
                units.append({'metodo': method, 'K': k, 'pliegue': fold, 'semilla': seed, 'K_real': len(S), **measures})
                selections.append((method, k, fold, seed, S))
    csv_escribir(OUT / 'unidades.csv', units)
    metrics = list(original)
    generator = np.random.default_rng(20261201)
    def boot(values):
        x = np.asarray(values, dtype=float)
        return x[generator.integers(0, len(x), (10000, len(x)))].mean(axis=1)
    summary = []
    for k in KS:
        for metric in metrics:
            rand = np.array([u[metric] for u in units if u['K'] == k and u['metodo'] == 'aleatorio'])
            hybrid = next(u[metric] for u in units if u['K'] == k and u['metodo'] == 'hibrido')
            for method in METHODS:
                x = np.array([u[metric] for u in units if u['K'] == k and u['metodo'] == method])
                bs = boot(x)
                counts = [np.count_nonzero(rand > val) if metric in BETTER_HIGH else np.count_nonzero(rand < val) for val in x]
                ratio = float(x.mean() / hybrid) if method == 'nsga2' else ''
                ratio_bs = bs / hybrid if method == 'nsga2' else None
                lo, hi = np.quantile(bs, [.025, .975])
                summary.append({'metodo': method, 'K': k, 'metrica': metric, 'n': len(x), 'media': x.mean(), 'ic95_inferior': lo, 'ic95_superior': hi, 'razon_nsga2_hibrido': ratio, 'razon_ic95_inferior': np.quantile(ratio_bs,.025) if ratio_bs is not None else '', 'razon_ic95_superior': np.quantile(ratio_bs,.975) if ratio_bs is not None else '', 'aleatorios_mejores_media_de_unidades': np.mean(counts), 'percentil_mejores': 100 * np.mean(counts) / len(rand)})
    csv_escribir(OUT / 'resumen.csv', summary)
    ratios = {row['metrica']: {'razon': row['razon_nsga2_hibrido'], 'ic95': [float(row['razon_ic95_inferior']), float(row['razon_ic95_superior'])]} for row in summary if row['metodo'] == 'nsga2' and row['K'] == 32 and row['metrica'] in PRIMARY}
    main_decision = clasificar([v['ic95'] for v in ratios.values()])
    sensitivity = []
    for kind, distances in [('geodesica', dv), ('euclidea', euclid)]:
        for frac in (.05, .1, .15):
            for method, k, fold, seed, S in selections:
                dmin = distances[S].min(axis=0)
                sensitivity.append({'distancia': kind, 'radio_fraccion_diametro_geodesico': frac, 'radio_mm': diametro * frac, 'metodo': method, 'K': k, 'pliegue': fold, 'semilla': seed, 'cobertura_media': float(dmin.mean()), 'fill_distance': float(dmin.max()), 'cobertura_radio': float(np.mean(dmin <= diametro * frac)), 'distancia_forma': distancia_forma(V[idx[S]], V[idx])})
    csv_escribir(OUT / 'sensibilidad_unidades.csv', sensitivity)
    sensibilidad_resumen = []
    for kind in ('geodesica', 'euclidea'):
        for frac in (.05, .1, .15):
            for k in KS:
                group = [x for x in sensitivity if x['distancia'] == kind and x['radio_fraccion_diametro_geodesico'] == frac and x['K'] == k]
                for metric in (*PRIMARY, 'cobertura_radio'):
                    random_values = np.array([x[metric] for x in group if x['metodo'] == 'aleatorio'])
                    ref = next(x[metric] for x in group if x['metodo'] == 'hibrido')
                    for method in METHODS:
                        vals = np.array([x[metric] for x in group if x['metodo'] == method])
                        samples = boot(vals)
                        counts = [np.count_nonzero(random_values > v) if metric == 'cobertura_radio' else np.count_nonzero(random_values < v) for v in vals]
                        ratio_samples = samples / ref if method == 'nsga2' else None
                        sensibilidad_resumen.append({'distancia': kind, 'radio_fraccion': frac, 'radio_mm': diametro * frac, 'K': k, 'metrica': metric, 'metodo': method, 'n': len(vals), 'media': float(vals.mean()), 'ic95_inferior': float(np.quantile(samples, .025)), 'ic95_superior': float(np.quantile(samples, .975)), 'razon_nsga2_hibrido': float(vals.mean() / ref) if ratio_samples is not None else '', 'razon_ic95_inferior': float(np.quantile(ratio_samples, .025)) if ratio_samples is not None else '', 'razon_ic95_superior': float(np.quantile(ratio_samples, .975)) if ratio_samples is not None else '', 'aleatorios_mejores_media_de_unidades': float(np.mean(counts)), 'percentil_mejores': float(5 * np.mean(counts))})
    csv_escribir(OUT / 'sensibilidad.csv', sensibilidad_resumen)
    alternatives = []
    for kind in ('geodesica', 'euclidea'):
        for frac in (.05, .1, .15):
            group = [x for x in sensitivity if x['distancia'] == kind and x['radio_fraccion_diametro_geodesico'] == frac and x['K'] == 32]
            rr = {}
            for metric in PRIMARY:
                ref = next(x[metric] for x in group if x['metodo'] == 'hibrido')
                x = [z[metric] for z in group if z['metodo'] == 'nsga2']
                bs = boot(x) / ref
                rr[metric] = {'razon': float(np.mean(x) / ref), 'ic95': [float(z) for z in np.quantile(bs, [.025, .975])]}
            if kind == 'geodesica':
                rr = ratios
            coverage = next(x for x in sensibilidad_resumen if x['distancia'] == kind and x['radio_fraccion'] == frac and x['K'] == 32 and x['metrica'] == 'cobertura_radio' and x['metodo'] == 'nsga2')
            alternatives.append({'distancia': kind, 'radio_fraccion': frac, 'metricas': rr, 'cobertura_radio': {'razon_nsga2_hibrido': coverage['razon_nsga2_hibrido'], 'ic95': [coverage['razon_ic95_inferior'], coverage['razon_ic95_superior']]}, 'decision': clasificar([v['ic95'] for v in rr.values()])})
    decision = {'K': 32, 'resultado': main_decision, 'razones_nsga2_sobre_hibrido': ratios, 'regla': 'no comparable si algún límite inferior > 1,10; comparable si los tres intervalos están dentro de [0,90,1,10]; indeterminado en otro caso', 'sentido': 'cobertura_media es una distancia geodésica (menor es mejor); cobertura_radio es fracción (mayor es mejor), pero no es primaria', 'alternativas': alternatives, 'conclusion_se_mantiene': all(a['decision'] == main_decision for a in alternatives), 'bootstrap': '10000 remuestreos de unidades; híbrido fijo; semillas y pliegues NSGA-II no independientes'}
    escribir_json(OUT / 'decision.json', decision)
    controls['sensibilidad'] = {'decision_principal': main_decision, 'se_mantiene': decision['conclusion_se_mantiene'], 'alternativas': [{'distancia': a['distancia'], 'radio_fraccion': a['radio_fraccion'], 'decision': a['decision']} for a in alternatives]}
    escribir_json(OUT / 'verificacion.json', controls)
    files = [BASE / f'docs/resultados/nsga2_historia/2obj_s{s}.npz' for s in range(5)] + [BASE / 'docs/resultados/nsga2_piloto.json']
    manifest = {'sha256': {str(p.relative_to(BASE)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}, 'subconjuntos': [{'metodo': method, 'K': k, 'pliegue': fold, 'semilla': seed, 'indices': S.tolist()} for method, k, fold, seed, S in selections], 'bootstrap_semilla': 20261201, 'comando': 'OPENBLAS_NUM_THREADS=1 python -m tools.validacion_geometria'}
    escribir_json(OUT / 'manifiesto.json', manifest)
    figuras(units, summary, alternatives, main_decision)
    print('controles aprobados; decisión:', main_decision, 'ratios:', ratios)


def figuras(units, summary, alternatives, result):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, metric in zip(axes, PRIMARY):
        rand = np.array([u[metric] for u in units if u['K'] == 32 and u['metodo'] == 'aleatorio'])
        ax.axhspan(rand.min(), rand.max(), alpha=.16, color='gray', label='Rango aleatorio (20)')
        for pos, name in enumerate(METHODS[1:]):
            vals = [u[metric] for u in units if u['K'] == 32 and u['metodo'] == name]
            row = next(x for x in summary if x['K'] == 32 and x['metodo'] == name and x['metrica'] == metric)
            ax.scatter(np.full(len(vals), pos) + np.linspace(-.12, .12, len(vals)), vals, s=15, alpha=.65)
            ax.plot([pos, pos], [row['ic95_inferior'], row['ic95_superior']], color='black', lw=2)
            ax.scatter([pos], [row['media']], color='black', s=18)
        ax.set_xticks(range(4), METHODS[1:], rotation=25)
        ax.set_title(metric.replace('_', ' '))
    axes[0].legend(fontsize=8)
    fig.suptitle('K=32: unidades y media con IC95')
    fig.tight_layout()
    for ext in ('png', 'pdf'): fig.savefig(OUT / f'F5_distribuciones.{ext}', dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for ax, metric in zip(axes.ravel(), (*PRIMARY, 'cobertura_radio')):
        for j, kind in enumerate(('geodesica', 'euclidea')):
            for i, frac in enumerate((.05, .1, .15)):
                alt = next(a for a in alternatives if a['distancia'] == kind and a['radio_fraccion'] == frac)
                data = alt['metricas'][metric] if metric != 'cobertura_radio' else {'razon': alt['cobertura_radio']['razon_nsga2_hibrido'], 'ic95': alt['cobertura_radio']['ic95']}
                x = i + (j - .5) * .2
                ax.plot([x, x], data['ic95'], color=('tab:blue', 'tab:orange')[j])
                ax.scatter(x, data['razon'], color=('tab:blue', 'tab:orange')[j], label=kind if i == 0 else None)
        ax.axhspan(.9, 1.1, color='gray', alpha=.15)
        ax.set_xticks(range(3), ['5 %', '10 %', '15 %'])
        ax.set_title(metric.replace('_', ' ')); ax.set_xlabel('Radio / diámetro geodésico')
    axes[0, 0].set_ylabel('Razón NSGA-II / híbrido'); axes[0, 0].legend()
    fig.suptitle('Sensibilidad de la decisión: ' + result)
    fig.tight_layout()
    for ext in ('png', 'pdf'): fig.savefig(OUT / f'F6_sensibilidad.{ext}', dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    main()
