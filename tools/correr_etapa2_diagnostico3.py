"""Tercer diagnóstico de etapa 2; ejecutar como módulo con UTAH2002_DIR."""
import hashlib
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.linalg import cholesky

from . import etapa2_probabilistico as P, utah2002_protocolo as protocolo
from .correr_etapa2_diagnostico import gradientes, metricas, particiones
from .correr_etapa2_piloto import BATCH, evaluar_modelo, parametros_prior, sistema_normalizado, transformar
from .correr_piloto2 import cargar_runs
from .utah2002_io import load_geometria
from .utah2002_particiones import cargar_manifiesto, verificar_hashes

DELTAS = (0.001, 0.01, 0.1, 0.3, 1., 3.)
SIGMAS = (1e-4, 1e-3, 1e-2, 1e-1)
BASE = Path(__file__).resolve().parents[1]
DEST = BASE / 'docs/resultados'


def memoria():
    m = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2
    if m >= 4:
        raise RuntimeError(f'memoria pico {m:.3f} GiB >= 4 GiB')
    return m


def prior(datos, grupos, norm, delta):
    assert 'I1' not in grupos
    if not np.isfinite(delta) or delta <= 0:
        raise ValueError('delta debe ser positivo y finito')
    media, cov = parametros_prior(datos, grupos, norm, delta)
    try:
        cholesky(cov, lower=True, check_finite=True)
    except np.linalg.LinAlgError as e:
        raise ValueError('Σx + δI no es definida positiva') from e
    return media, cov


def resumen(ms):
    return {k: float(np.mean([m[k] for m in ms])) for k in ('nll', 'anchura_90', 're', 'cc', 'rmse')} | {
        'cobertura': {k: float(np.mean([m['cobertura'][k] for m in ms])) for k in ('50', '90', '95')}}


def baseline(datos, rotaciones, geo, selecciones, log):
    cs = {(d, s): {'delta': d, 'sigma2': s, 'rotaciones': {}} for d in DELTAS for s in SIGMAS}
    for val, grupos in rotaciones.items():
        assert 'I1' not in set(grupos) | {val}
        norm = P.normalizacion(datos, grupos)
        y, x = transformar(datos, [val], norm)
        a, offset = sistema_normalizado(geo['A'], norm)
        for d in DELTAS:
            media, cov = prior(datos, grupos, norm, d)
            for s in SIGMAS:
                ms = {}
                for metodo, indices in selecciones.items():
                    mu, var = P.posterior_gaussiano(a[indices], y[:, indices].T - offset[indices, None], media, cov, s)
                    ms[metodo] = metricas(mu, var[:, None], x.T)
                cs[d, s]['rotaciones'][val] = ms
                memoria()
        print(f'Baseline: rotación {val} terminada', file=log, flush=True)
    for c in cs.values():
        c['media_validacion'] = resumen([m for rot in c['rotaciones'].values() for m in rot.values()])
    elegido = min(cs.values(), key=lambda c: c['media_validacion']['nll'])
    return {'candidatos': list(cs.values()), 'delta_elegido': elegido['delta'], 'sigma2_elegido': elegido['sigma2'],
            'validacion_elegido': elegido['media_validacion'], 'validacion_anterior': cs[0.1, 0.001]['media_validacion']}


def evaluar(red, y, x, pos, mascara_completa=False):
    red.eval(); rng = np.random.default_rng(987); mus, lvs = [], []
    with torch.no_grad():
        for i in range(0, len(y), BATCH):
            yy = y[i:i+BATCH]
            m = np.ones((len(yy), 192), np.float32) if mascara_completa else P.mascaras(len(yy), rng)
            mu, lv = red(torch.from_numpy(yy), torch.from_numpy(m), pos)
            mus.append(mu.numpy()); lvs.append(lv.numpy())
    mu, lv = np.concatenate(mus), np.concatenate(lvs)
    r = metricas(mu.T, np.exp(lv.T), x.T)
    r.update(exp_logvar_min=float(np.exp(lv).min()), exp_logvar_mediana=float(np.median(np.exp(lv))),
             exp_logvar_max=float(np.exp(lv).max()), saturacion=float(np.mean(np.abs(lv) >= 3.9)))
    return r


def calentar(y, x, pos, grupos, log):
    assert 'I1' not in grupos
    torch.manual_seed(0); rng = np.random.default_rng(0)
    red = P.modelo(); optim = torch.optim.Adam(red.parameters(), lr=1e-3)
    curva = [{'paso': 0, **evaluar(red, y, x, pos, True)}]
    for paso in range(1, 3001):
        idx = rng.choice(len(y), BATCH, replace=False)
        mu, _ = red(torch.from_numpy(y[idx]), torch.from_numpy(P.mascaras(BATCH, rng)), pos)
        loss = (mu - torch.from_numpy(x[idx])).square().mean()
        if not torch.isfinite(loss): raise ValueError('MSE no finito')
        optim.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(red.parameters(), 5, error_if_nonfinite=True); optim.step()
        if paso % 100 == 0:
            curva.append({'paso': paso, 'mse_lote': float(loss.item()), **evaluar(red, y, x, pos, True)})
            red.train(); memoria()
            if paso % 500 == 0: print(f'Calentamiento {grupos}: paso {paso}', file=log, flush=True)
    inicial, final = curva[0], curva[-1]
    criterios = {'cc_mayor_igual_0_95': final['cc'] >= .95, 'rmse_menor_igual_0_30': final['rmse'] <= .30,
                 'reduccion_rmse_mayor_igual_50_por_ciento': final['rmse'] <= .5 * inicial['rmse']}
    return red, {'curva': curva, 'criterios': criterios, 'superada': all(criterios.values()),
                 'rmse_inicial': inicial['rmse'], 'rmse_final': final['rmse'], 'cc_final': final['cc'],
                 'reduccion_rmse': 1 - final['rmse'] / inicial['rmse']}


def entrenar(datos, grupos, val, pos, log, epocas=50, preparado=None):
    assert 'I1' not in set(grupos) | ({val} if val else set())
    norm = P.normalizacion(datos, grupos); y, x = transformar(datos, grupos, norm)
    if preparado is None:
        idx = np.random.default_rng(0).choice(len(y), 256, replace=False)
        red, warm = calentar(y[idx], x[idx], pos, grupos, log)
    else:
        red, warm = preparado
    if val: vy, vx = transformar(datos, [val], norm)
    optim = torch.optim.Adam(red.parameters(), lr=1e-4); rng = np.random.default_rng(0)
    mejor, seleccion, espera, historia = float('inf'), 0, 0, []
    for ep in range(1, epocas + 1):
        inicio = time.perf_counter(); red.train(); maximos, medianas = [], []
        for idx in np.array_split(rng.permutation(len(y)), int(np.ceil(len(y) / BATCH))):
            mu, lv = red(torch.from_numpy(y[idx]), torch.from_numpy(P.mascaras(len(idx), rng)), pos)
            loss = P.perdida(torch.from_numpy(x[idx]), mu, lv)
            if not torch.isfinite(loss): raise ValueError('NLL no finita')
            optim.zero_grad(); loss.backward(); mx, md = gradientes(red); maximos.append(mx); medianas.append(md)
            torch.nn.utils.clip_grad_norm_(red.parameters(), 5, error_if_nonfinite=True); optim.step()
        r = {'epoca': ep, 'gradiente_maximo': max(maximos), 'gradiente_mediano': float(np.median(medianas))}
        if val:
            r.update(evaluar(red, vy, vx, pos))
            if r['nll'] < mejor: mejor, seleccion, espera = r['nll'], ep, 0
            else: espera += 1
        r.update(tiempo_s=time.perf_counter()-inicio, memoria_pico_gib=memoria()); historia.append(r)
        print(f'NLL {val or "final"}: {r}', file=log, flush=True)
        if val and espera >= 10: break
    return red, norm, seleccion if val else epocas, historia, warm


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    torch.set_num_threads(1); inicio = time.perf_counter()
    root = os.environ['UTAH2002_DIR']
    assert root == '/home/carlos/Documents/ECG_PROJ/Clase/Dataset/Utah-2002-05-15'
    out, logpath = DEST / 'etapa2_diagnostico3.json', DEST / 'etapa2_diagnostico3.log'
    figuras = [DEST / 'figuras/etapa2_diagnostico3_curvas.png', DEST / 'figuras/etapa2_diagnostico3_baseline.png']
    if any(p.exists() for p in [out, logpath, *figuras]): raise FileExistsError('una salida ya existe')
    hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in DEST.glob('*.json')}
    resultado = {'estado': 'en_curso', 'torch_version': torch.__version__, 'hipotesis': 'representación agregada de 64 valores por muestra',
                 'defecto_mascara': None, 'fuga': {'I1_excluido_ajuste_normalizacion_calentamiento_seleccion_y_parada': True}}
    with logpath.open('x', encoding='utf8', buffering=1) as log:
        try:
            test = subprocess.run([sys.executable, '-m', 'pytest', '-q', '-p', 'no:cacheprovider', 'tests/test_etapa2_mascaras.py'], cwd=BASE, capture_output=True, text=True)
            print(test.stdout, test.stderr, file=log, flush=True)
            resultado['mascaras'] = {'codigo': test.returncode, 'salida': test.stdout + test.stderr}
            if test.returncode:
                resultado.update(estado='detenido_por_mascaras', defecto_mascara=test.stdout + test.stderr)
                return
            manifiesto = cargar_manifiesto(BASE / 'tools/utah2002_manifest.json')
            if verificar_hashes(root, manifiesto): raise ValueError('dataset no coincide con manifiesto')
            externo, rotaciones = particiones()
            assert set(externo) == {'Control', 'I2', 'I3'} and all('I1' not in set(g) | {v} for v, g in rotaciones.items())
            geo = protocolo.geometria_electrodos(root)
            pos = np.asarray(load_geometria(root)['tank_192']['pts'], float).T
            pos = torch.from_numpy(((pos-pos.mean(axis=0))/pos.std(axis=0)).astype('float32'))
            _, datos = cargar_runs(root, externo)
            assert 'I1' not in datos
            selecciones = {m: protocolo.seleccion(geo, m, 32, 0)[0] for m in protocolo.METODOS}
            b = baseline(datos, rotaciones, geo, selecciones, log); resultado['baseline'] = b
            fig, ax = plt.subplots()
            for d in DELTAS:
                ax.plot(SIGMAS, [next(c for c in b['candidatos'] if c['delta']==d and c['sigma2']==s)['media_validacion']['cobertura']['90'] for s in SIGMAS], marker='o', label=f'δ={d}')
            ax.axhline(.9, color='black', linestyle='--'); ax.set(xscale='log', xlabel='σ²', ylabel='Cobertura 90 %'); ax.legend(); fig.tight_layout(); fig.savefig(figuras[1]); plt.close(fig)
            # La selección del baseline está cerrada antes de cargar I1.
            norm_b = P.normalizacion(datos, externo); a, offset = sistema_normalizado(geo['A'], norm_b)
            pares = {'elegido': (b['delta_elegido'], b['sigma2_elegido']), 'anterior': (.1, .001)}
            priors = {k: prior(datos, externo, norm_b, d) for k, (d, _) in pares.items()}
            runs, _ = cargar_runs(root, ['I1']); resultados = {}
            for metodo, s in selecciones.items():
                acum = {k: {'x': [], 'mu': [], 'var': []} for k in pares}
                for _, run in runs['I1']:
                    yn = (run['torso'][s] - norm_b['y_media'][s, None]) / norm_b['y_desviacion'][s, None]
                    for k, (_, sigma) in pares.items():
                        mu, var = P.posterior_gaussiano(a[s], yn-offset[s, None], *priors[k], sigma)
                        mu = mu * norm_b['x_desviacion'][:, None] + norm_b['x_media'][:, None]
                        var = np.broadcast_to(var[:, None] * norm_b['x_desviacion'][:, None]**2, mu.shape)
                        for z, v in [('x', run['cage']), ('mu', mu), ('var', var)]: acum[k][z].append(v)
                resultados[metodo] = {k: metricas(*(np.concatenate(v[z], axis=1) for z in ('mu', 'var', 'x'))) for k, v in acum.items()}
            b['I1_por_metodo'] = resultados
            b['I1_media_elegido'] = resumen([r['elegido'] for r in resultados.values()]); b['I1_media_anterior'] = resumen([r['anterior'] for r in resultados.values()])
            del runs, resultados
            grupos = rotaciones['I2']; assert set(grupos) == {'Control', 'I3'} and 'I1' not in grupos
            norm = P.normalizacion(datos, grupos); y, x = transformar(datos, grupos, norm)
            idx = np.random.default_rng(0).choice(len(y), 256, replace=False)
            red, warm = calentar(y[idx], x[idx], pos, grupos, log)
            warm.update(grupos_ajuste=grupos, indices_frames=idx.tolist(), mascara_evaluacion='K=192', semilla=0)
            resultado['sobreajuste'] = warm
            historias = {}; red_final = None
            if warm['superada']:
                epocas = {}
                for val, gs in rotaciones.items():
                    preparado = (red, warm) if val == 'I2' else None
                    _, _, ep, hist, cw = entrenar(datos, gs, val, pos, log, preparado=preparado)
                    historias[val] = {'epocas': hist, 'calentamiento': cw}; epocas[val] = ep
                final = int(np.median(list(epocas.values())))
                red_final, norm_final, _, hist_final, warm_final = entrenar(datos, externo, None, pos, log, epocas=final)
                resultado['red'] = {'rotaciones': historias, 'epocas_elegidas': epocas, 'epoca_final': final, 'reentrenamiento': hist_final, 'calentamiento_final': warm_final,
                                    'diagnostico_saturacion': {v: ('saturación persistente >10 %' if h['epocas'][-1]['saturacion'] > .1 else 'sin saturación persistente') for v, h in historias.items()}}
                runs_red, _ = cargar_runs(root, ['I1'])
                resultados_red = {}
                for metodo, sensores in selecciones.items():
                    xs, mus, vars_ = [], [], []
                    for _, run in runs_red['I1']:
                        mu, var = evaluar_modelo(red_final, norm_final, run, sensores, pos)
                        xs.append(run['cage']); mus.append(mu); vars_.append(var)
                    resultados_red[metodo] = metricas(np.concatenate(mus, axis=1), np.concatenate(vars_, axis=1), np.concatenate(xs, axis=1))
                resultado['red']['I1_por_metodo'] = resultados_red
                resultado['estado'] = 'completado'
            else:
                resultado['estado'] = 'detenido_por_sobreajuste'
                resultado['red'] = {'diagnostico': 'No se cumplen todos los criterios de 2a; continuación NLL no ejecutada.'}
            fig, axs = plt.subplots(1, 3, figsize=(13, 4))
            for ax, k in zip(axs, ('rmse', 'cc', 'nll')):
                ax.plot([r['paso'] for r in warm['curva']], [r[k] for r in warm['curva']], label='MSE, K=192')
                ax.set(xlabel='Paso de calentamiento', ylabel=k.upper())
                if historias:
                    ax2 = ax.twiny()
                    for v, h in historias.items(): ax2.plot([r['epoca'] for r in h['epocas']], [r[k] for r in h['epocas']], linestyle='--', label=v)
                    ax2.set_xlabel('Época NLL'); ax2.legend(fontsize='x-small', loc='lower right')
            fig.tight_layout(); fig.savefig(figuras[0]); plt.close(fig)
        except Exception as e:
            resultado.update(estado='error', error=f'{type(e).__name__}: {e}')
            raise
        finally:
            resultado['tiempo_total_s'] = time.perf_counter()-inicio
            resultado['memoria_pico_gib'] = memoria()
            resultado['hashes_json_previos_sin_cambios'] = all(hashlib.sha256(Path(p).read_bytes()).hexdigest() == h for p, h in hashes.items())
            resultado['hashes_json_previos'] = hashes
            out.write_text(json.dumps(resultado, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf8')
            print(f"Estado: {resultado['estado']}; tiempo {resultado['tiempo_total_s']:.1f} s", file=log, flush=True)


if __name__ == '__main__': main()
