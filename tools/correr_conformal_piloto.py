"""Piloto conformal, ejecutado con el dataset fijado por UTAH2002_DIR."""
import hashlib
import json
import os
import resource
import time
from pathlib import Path

import numpy as np
from scipy.special import ndtri
from . import conformal as C, etapa2_probabilistico as P, utah2002_protocolo as protocolo
from .correr_etapa2_diagnostico3 import DELTAS, SIGMAS
from .correr_etapa2_piloto import parametros_prior, sistema_normalizado
from .correr_piloto2 import cargar_runs
from .utah2002_particiones import cargar_manifiesto, verificar_hashes
from .utah2002_tikhonov import metricas

BASE = Path(__file__).resolve().parents[1]
DEST = BASE / 'docs/resultados'
GRUPOS = ('Control', 'I2', 'I3')
NIVELES = {'50': (.5, .20), '90': (.9, .10), '95': (.95, .05)}


def hash_file(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def prediccion(run, indices, norm, a, offset, prior, sigma2):
    yn = (run['torso'][indices] - norm['y_media'][indices, None]) / norm['y_desviacion'][indices, None]
    mu, var = P.posterior_gaussiano(a[indices], yn - offset[indices, None], *prior, sigma2)
    return (mu * norm['x_desviacion'][:, None] + norm['x_media'][:, None],
            np.sqrt(var)[:, None] * norm['x_desviacion'][:, None])


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    inicio = time.perf_counter()
    root = os.environ['UTAH2002_DIR']
    assert root == '/home/carlos/Documents/ECG_PROJ/Clase/Dataset/Utah-2002-05-15'
    salida, logpath = DEST/'conformal_piloto.json', DEST/'conformal_piloto.log'
    figs = [DEST/'figuras/conformal_cobertura.png', DEST/'figuras/conformal_anchura.png']
    if any(p.exists() for p in (salida, logpath, *figs)): raise FileExistsError('salida ya existente')
    hashes = {str(p.relative_to(BASE)): hash_file(p) for p in DEST.rglob('*.json')}
    resultado = {'estado': 'en_curso', 'hashes_json_previos': hashes,
                 'advertencias': ['Los frames de un run están correlacionados temporalmente; los scores no son intercambiables y la garantía conformal marginal no se aplica estrictamente a I1. Los cuantiles son calibración empírica.', 'El cambio de distribución entre grupos y protocolos de estimulación rompe la intercambiabilidad.', 'El modelo final usa tres grupos y los scores de calibración modelos con dos grupos; desajuste considerado conservador, sin garantía de conservadurismo.'],
                 'definiciones': {'indice_run': 'posición desde cero en orden ascendente; impar selección, par calibración', 'scores': 'globales sobre grupos, runs, nodos, frames y cuatro métodos', 'is_alpha': {'50': .20, '90': .10, '95': .05}, 'agregado': 'media ponderada por número de valores nodo-frame'}}
    with logpath.open('x', encoding='utf8', buffering=1) as log:
        try:
            if verificar_hashes(root, cargar_manifiesto(BASE/'tools/utah2002_manifest.json')): raise ValueError('dataset no coincide con manifiesto')
            geo = protocolo.geometria_electrodos(root)
            selecciones = {m: protocolo.seleccion(geo, m, 32, 0)[0] for m in protocolo.METODOS}
            runs, datos = cargar_runs(root, GRUPOS)
            assert set(datos) == set(GRUPOS) and 'I1' not in datos and 'I1' not in runs
            seleccion, calibracion = C.dividir_runs(runs)
            resultado['separacion'] = {'seleccion': seleccion, 'calibracion': calibracion}
            candidatos = {(d, s): [] for d in DELTAS for s in SIGMAS}
            scores = {g: [] for g in GRUPOS}
            for g in GRUPOS:
                ajuste = tuple(h for h in GRUPOS if h != g)
                assert 'I1' not in ajuste and g not in ajuste
                assert not set(seleccion[g]) & set(calibracion[g])
                assert all((g, r) not in {(h, rr) for h in ajuste for rr, _ in runs[h]} for r in calibracion[g])
                norm = P.normalizacion(datos, ajuste)
                a, off = sistema_normalizado(geo['A'], norm)
                rs = [r for numero, r in runs[g] if numero in seleccion[g]]
                datos_s = {k: np.concatenate([r[k] for r in rs], axis=1) for k in ('torso', 'cage')}
                for d in DELTAS:
                    prior = parametros_prior(datos, ajuste, norm, d)
                    for s in SIGMAS:
                        for idx in selecciones.values():
                            mu, sd = prediccion(datos_s, idx, norm, a, off, prior, s)
                            # NLL del diagnóstico 3 se midió en unidades normalizadas.
                            error = (datos_s['cage'] - mu) / norm['x_desviacion'][:, None]
                            var = (sd / norm['x_desviacion'][:, None])**2
                            candidatos[d, s].append(float(np.mean((np.log(2*np.pi*var) + error**2/var)/2)))
                prior = parametros_prior(datos, ajuste, norm, .1)
                for numero, run in runs[g]:
                    if numero not in calibracion[g]: continue
                    assert numero not in seleccion[g]
                    for idx in selecciones.values():
                        mu, sd = prediccion(run, idx, norm, a, off, prior, .001)
                        scores[g].append((np.abs(run['cage'] - mu) / sd).astype(np.float64))
                print(f'Rotación {g} terminada', file=log, flush=True)
            elegido = min(candidatos, key=lambda k: np.mean(candidatos[k]))
            resultado['seleccion_hiperparametros'] = {'delta': elegido[0], 'sigma2': elegido[1], 'congelados': {'delta': .1, 'sigma2': .001}, 'criterio': 'media NLL normalizada entre grupos y métodos', 'candidatos': [{'delta': d, 'sigma2': s, 'nll': float(np.mean(v))} for (d, s), v in candidatos.items()]}
            qs = C.cuantiles(scores)
            for v in qs.values(): v['runs_calibracion'] = sum(map(len, calibracion.values()))
            resultado['cuantiles'] = qs
            assert 'I1' not in scores and set(scores) == set(GRUPOS)
            del scores
            prev = json.loads((DEST/'etapa2_diagnostico4.json').read_text())
            s_previo = prev['validacion_interna']['calibracion']['s']
            resultado['factor_previo'] = s_previo
            norm = P.normalizacion(datos, GRUPOS); a, off = sistema_normalizado(geo['A'], norm)
            prior = parametros_prior(datos, GRUPOS, norm, .1)
            assert 'I1' not in datos and 'I1' not in seleccion and 'I1' not in calibracion
            runs_i1, _ = cargar_runs(root, ['I1'])
            resultados = {}; agregados = {}; maxdiff = 0.
            for metodo, idx in selecciones.items():
                registros = []; conjuntos = {'x': [], 'mu': [], 'sd': []}
                for numero, run in runs_i1['I1']:
                    mu, sd = prediccion(run, idx, norm, a, off, prior, .001)
                    mu_cal = mu.copy(); maxdiff = max(maxdiff, float(np.max(np.abs(mu-mu_cal))))
                    met = metricas(mu, run['cage']); met_cal = metricas(mu_cal, run['cage'])
                    assert met == met_cal
                    reg = {'run': numero, 'n': int(mu.size), 'media_antes': met, 'media_despues': met_cal,
                           'nll_gaussiana': float(np.mean((np.log(2*np.pi*sd**2) + ((run['cage']-mu)/sd)**2)/2)), 'niveles': {}}
                    for nivel, (nominal, alpha) in NIVELES.items():
                        z = float(ndtri((1+nominal)/2))
                        reg['niveles'][nivel] = {nombre: C.evaluar_intervalo(run['cage'], *C.intervalos(mu_cal, sd, factor), alpha) for nombre, factor in [('gaussiano', z), ('escala', z*s_previo), ('conformal', qs[nivel]['q'])]}
                    registros.append(reg)
                    for key, val in [('x', run['cage']), ('mu', mu), ('sd', np.broadcast_to(sd, mu.shape))]: conjuntos[key].append(val)
                total = sum(r['n'] for r in registros)
                agregados[metodo] = {nivel: {nombre: {k: sum(r['n'] * r['niveles'][nivel][nombre][k] for r in registros)/total for k in ('cobertura', 'anchura', 'is')} for nombre in ('gaussiano', 'escala', 'conformal')} for nivel in NIVELES}
                resultados[metodo] = registros
                print(f'I1 {metodo} evaluado', file=log, flush=True)
            resultado.update(prueba_externa={'grupo': 'I1', 'K': 32, 'semilla': 0, 'por_metodo': resultados, 'agregados': agregados}, media={'diferencia_maxima': maxdiff, 'rmse_cc_re_identicos_por_run': True}, fuga={'I1_excluido_de_prior_seleccion_y_cuantiles': True, 'cuantiles_congelados_antes_de_cargar_I1': True, 'calibracion_excluida_del_prior_propio': True, 'cuantiles_independientes_de_runs_seleccion': False, 'motivo_dependencia_seleccion': 'Los priors de los otros dos grupos completos incluyen sus runs de selección; modificar esos runs puede cambiar los scores y cuantiles de calibración.'})
            assert maxdiff == 0
            fig, axes = plt.subplots(1, 4, figsize=(14, 3.5), sharey=True)
            for ax, (metodo, res) in zip(axes, agregados.items()):
                for nombre in ('gaussiano', 'escala', 'conformal'):
                    ax.plot([.5, .9, .95], [res[n][nombre]['cobertura'] for n in NIVELES], marker='o', label=nombre)
                ax.plot([.5, .95], [.5, .95], 'k--'); ax.set(title=metodo, xlabel='Cobertura nominal', ylim=(0, 1))
            axes[0].set_ylabel('Cobertura empírica'); axes[-1].legend(fontsize='small'); fig.tight_layout(); fig.savefig(figs[0]); plt.close(fig)
            fig, ax = plt.subplots(figsize=(8, 4)); xx = np.arange(len(agregados))
            for j, nombre in enumerate(('gaussiano', 'escala', 'conformal')):
                ax.bar(xx+(j-1)*.25, [v['90'][nombre]['anchura'] for v in agregados.values()], .25, label=nombre)
            ax.set_xticks(xx, list(agregados)); ax.set_ylabel('Anchura media al 90 %'); ax.legend(); fig.tight_layout(); fig.savefig(figs[1]); plt.close(fig)
            resultado['estado'] = 'parcial'
        except Exception as e:
            resultado.update(estado='error', error=f'{type(e).__name__}: {e}')
            print(resultado['error'], file=log, flush=True)
            raise
        finally:
            resultado['tiempo_total_s'] = time.perf_counter()-inicio
            resultado['memoria_pico_gib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**2
            resultado['hashes_json_previos_sin_cambios'] = all((BASE/p).is_file() and hash_file(BASE/p) == h for p, h in hashes.items())
            if resultado['memoria_pico_gib'] >= 4 or not resultado['hashes_json_previos_sin_cambios']: resultado['estado'] = 'error'
            salida.write_text(json.dumps(resultado, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf8')
            print(f"Estado {resultado['estado']}; tiempo {resultado['tiempo_total_s']:.2f}s; memoria {resultado['memoria_pico_gib']:.3f} GiB", file=log, flush=True)


if __name__ == '__main__': main()
