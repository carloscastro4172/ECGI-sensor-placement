"""Diagnóstico anidado de la etapa 2; ejecutar con UTAH2002_DIR definido."""
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from . import etapa2_probabilistico as P
from . import utah2002_protocolo as protocolo
from .correr_etapa2_piloto import (BATCH, DELTAS, comprobar_limites, evaluar_modelo,
                                    parametros_prior, sistema_normalizado, transformar)
from .correr_piloto2 import cargar_runs
from .utah2002_forward import correlacion_espacial
from .utah2002_io import load_geometria
from .utah2002_particiones import cargar_manifiesto, pliegues, verificar_hashes

SIGMAS = (1e-4, 1e-3, 1e-2, 1e-1)


def particiones():
    fold = pliegues()['I1']
    externo = fold['entrenamiento']
    rotaciones = {g: v['ajuste'] for g, v in fold['interno'].items()}
    assert set(externo) == {'Control', 'I2', 'I3'}
    assert all('I1' not in set(a) | {v} and set(a) == set(externo) - {v}
               for v, a in rotaciones.items())
    return externo, rotaciones


def elegir_baseline(candidatos):
    return min(candidatos, key=lambda c: np.mean(c['nll_validacion']))


def gradientes(red):
    normas = [p.grad.detach().norm().item() for p in red.parameters() if p.grad is not None]
    return max(normas, default=0.0), float(np.median(normas)) if normas else 0.0


def sobreajuste(y, x, posicion, modelo=None, pasos=300):
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    red = P.modelo() if modelo is None else modelo
    optim = torch.optim.Adam(red.parameters(), lr=0.001)
    pos = torch.as_tensor(posicion, dtype=torch.float32)
    perdidas, maximos, medianas, rangos = [], [], [], []
    finitos = True
    for _ in range(pasos):
        idx = rng.choice(len(y), BATCH, replace=False)
        mu, lv = red(torch.from_numpy(y[idx]), torch.from_numpy(P.mascaras(BATCH, rng)), pos)
        loss = P.perdida(torch.from_numpy(x[idx]), mu, lv)
        if not torch.isfinite(loss):
            finitos = False
            break
        optim.zero_grad()
        loss.backward()
        maximo, mediana = gradientes(red)
        if not np.isfinite([maximo, mediana]).all():
            finitos = False
            break
        torch.nn.utils.clip_grad_norm_(red.parameters(), 5, error_if_nonfinite=True)
        optim.step()
        perdidas.append(float(loss.item()))
        maximos.append(maximo)
        medianas.append(mediana)
        rangos.append([float(torch.exp(lv).min().item()), float(torch.exp(lv).max().item())])
        comprobar_limites()
    red.eval()
    rng_val = np.random.default_rng(987)
    with torch.no_grad():
        pred = []
        for i in range(0, len(y), BATCH):
            yy = y[i:i+BATCH]
            mu, _ = red(torch.from_numpy(yy), torch.from_numpy(P.mascaras(len(yy), rng_val)), pos)
            pred.append(mu.numpy())
    mu = np.concatenate(pred)
    rmse = float(np.sqrt(np.mean((mu - x) ** 2)))
    cc = correlacion_espacial(mu.T, x.T)
    n = min(32, len(perdidas) // 2)
    inicial = float(np.mean(perdidas[:n])) if n else None
    final = float(np.mean(perdidas[-n:])) if n else None
    criterios = {'perdida_menor_mitad': bool(n and final < 0.5 * inicial),
                 'rmse_menor_0_2': bool(np.isfinite(rmse) and rmse < 0.2),
                 'cc_mayor_0_9': bool(np.isfinite(cc) and cc > 0.9),
                 'perdidas_gradientes_finitos': finitos}
    return {'superada': all(criterios.values()), 'criterios': criterios, 'pasos': len(perdidas),
            'perdida_inicial_media': inicial, 'perdida_final_media': final,
            'ventana_media_pasos': n, 'rmse_normalizado': rmse if np.isfinite(rmse) else None,
            'cc_espacial_mediana': cc if np.isfinite(cc) else None, 'curva_perdida': perdidas,
            'gradiente_maximo_por_paso': maximos, 'gradiente_mediano_por_paso': medianas,
            'exp_logvar_rango_por_paso': rangos}


def metricas(mu, var, x):
    m = P.metricas_probabilisticas(mu, var, x)
    m['anchura_90'] = float(2 * 1.6448536269514722 * np.sqrt(var).mean())
    return m


def diagnosticar_baseline(datos, rotaciones, geo, selecciones):
    candidatos = [{'delta': d, 'sigma2': s, 'nll_validacion': [], 'rotaciones': {}}
                  for d in DELTAS for s in SIGMAS]
    escalas = {}
    for val, ajuste in rotaciones.items():
        assert 'I1' not in set(ajuste) | {val}
        norm = P.normalizacion(datos, ajuste)
        ya, xa = transformar(datos, ajuste, norm)
        yv, xv = transformar(datos, [val], norm)
        a, offset = sistema_normalizado(geo['A'], norm)
        prior_ref, cov_ref = parametros_prior(datos, ajuste, norm, 0.01)
        s = selecciones['aleatorio']
        ref, _ = P.posterior_gaussiano(a[s], ya[:, s].T - offset[s, None], prior_ref, cov_ref, 0.01)
        residuo = ya[:, s].T - offset[s, None] - a[s] @ ref
        escalas[val] = {'varianza_y_por_canal': ya.var(axis=0).tolist(),
                         'varianza_y_media': float(ya.var(axis=0).mean()),
                         'varianza_residual_referencia': float(np.var(residuo)),
                         'referencia': 'ajuste, aleatorio K=32, delta=0.01, sigma2=0.01'}
        for delta in DELTAS:
            prior, cov = parametros_prior(datos, ajuste, norm, delta)
            for sigma in SIGMAS:
                c = next(c for c in candidatos if c['delta'] == delta and c['sigma2'] == sigma)
                por_metodo = {}
                for metodo, s in selecciones.items():
                    mu, var = P.posterior_gaussiano(a[s], yv[:, s].T - offset[s, None], prior, cov, sigma)
                    por_metodo[metodo] = metricas(mu, var[:, None], xv.T)
                c['rotaciones'][val] = por_metodo
                c['nll_validacion'].append(float(np.mean([m['nll'] for m in por_metodo.values()])))
                comprobar_limites()
    elegido = elegir_baseline(candidatos)
    return {'escalas': escalas, 'justificacion_escala': 'y se normaliza por canal con el ajuste; sigma2 expresa varianza de ruido en unidades normalizadas. Se registra la varianza residual del ajuste de referencia para compararla con la rejilla.',
            'interpretacion_sigma2': f"La varianza residual de referencia oscila entre {min(e['varianza_residual_referencia'] for e in escalas.values()):.6g} y {max(e['varianza_residual_referencia'] for e in escalas.values()):.6g}; sigma2={elegido['sigma2']} se expresa en esa escala normalizada y se eligió por NLL de validación.",
            'candidatos': candidatos, 'delta_elegido': elegido['delta'], 'sigma2_elegido': elegido['sigma2'],
            'nll_validacion_media': float(np.mean(elegido['nll_validacion'])),
            'sigma2_en_borde': elegido['sigma2'] in (SIGMAS[0], SIGMAS[-1])}


def entrenar(datos, grupos, validacion, posicion, epocas, log):
    assert 'I1' not in set(grupos) | ({validacion} if validacion else set())
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    norm = P.normalizacion(datos, grupos)
    y, x = transformar(datos, grupos, norm)
    if validacion:
        vy, vx = transformar(datos, [validacion], norm)
    red = P.modelo()
    opt = torch.optim.Adam(red.parameters(), lr=0.001)
    pos = torch.as_tensor(posicion, dtype=torch.float32)
    mejor, elegida, espera = float('inf'), 0, 0
    historia = []
    for ep in range(epocas):
        inicio = time.perf_counter()
        red.train()
        suma, maximos, medianas = 0., [], []
        for idx in np.array_split(rng.permutation(len(y)), int(np.ceil(len(y) / BATCH))):
            mu, lv = red(torch.from_numpy(y[idx]), torch.from_numpy(P.mascaras(len(idx), rng)), pos)
            loss = P.perdida(torch.from_numpy(x[idx]), mu, lv)
            if not torch.isfinite(loss):
                raise ValueError('pérdida no finita')
            opt.zero_grad()
            loss.backward()
            mx, md = gradientes(red)
            maximos.append(mx); medianas.append(md)
            torch.nn.utils.clip_grad_norm_(red.parameters(), 5, error_if_nonfinite=True)
            opt.step()
            suma += loss.item() * len(idx)
            comprobar_limites(inicio)
        registro = {'epoca': ep + 1, 'perdida_train': suma / len(y),
                    'gradiente_maximo': max(maximos), 'gradiente_mediano': float(np.median(medianas))}
        if validacion:
            red.eval(); rng_val = np.random.default_rng(987)
            total, minimo, maximo, saturados, nodos = 0., float('inf'), 0., 0, 0
            with torch.no_grad():
                for i in range(0, len(vy), BATCH):
                    yy = vy[i:i+BATCH]
                    mu, lv = red(torch.from_numpy(yy), torch.from_numpy(P.mascaras(len(yy), rng_val)), pos)
                    total += P.perdida(torch.from_numpy(vx[i:i+BATCH]), mu, lv).item() * len(yy)
                    minimo = min(minimo, torch.exp(lv).min().item()); maximo = max(maximo, torch.exp(lv).max().item())
                    saturados += (lv.abs() >= 3.99).sum().item(); nodos += lv.numel()
                    comprobar_limites(inicio)
            valor = total / len(vy)
            registro.update(perdida_val=valor, exp_logvar_min=minimo, exp_logvar_max=maximo,
                            fraccion_saturada=saturados / nodos)
            if valor < mejor:
                mejor, elegida, espera = valor, ep + 1, 0
            else:
                espera += 1
        registro.update(tiempo_s=time.perf_counter() - inicio, memoria_pico_gib=comprobar_limites(inicio))
        historia.append(registro)
        print(f'{validacion or "final"} época {ep + 1}: {registro}', file=log, flush=True)
        if validacion and espera >= 10:
            break
    return red, norm, elegida if validacion else epocas, historia


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    torch.set_num_threads(1)
    inicio = time.perf_counter()
    base = Path(__file__).resolve().parents[1]
    destino = base / 'docs/resultados'
    salida_path = destino / 'etapa2_diagnostico.json'
    log_path = destino / 'etapa2_diagnostico.log'
    if salida_path.exists() or log_path.exists():
        raise FileExistsError('los resultados de diagnóstico ya existen')
    root = os.environ['UTAH2002_DIR']
    with log_path.open('x', encoding='utf-8', buffering=1) as log:
        manifiesto = cargar_manifiesto(base / 'tools/utah2002_manifest.json')
        if verificar_hashes(root, manifiesto):
            raise ValueError('el dataset no coincide con el manifiesto')
        externo, rotaciones = particiones()
        assert 'I1' not in externo and all('I1' not in set(a) | {v} for v, a in rotaciones.items())
        geo = protocolo.geometria_electrodos(root)
        pos = np.asarray(load_geometria(root)['tank_192']['pts'], float).T
        pos = ((pos - pos.mean(axis=0)) / pos.std(axis=0)).astype('float32')
        _, datos = cargar_runs(root, externo)
        selecciones = {m: protocolo.seleccion(geo, m, 32, 0)[0] for m in protocolo.METODOS}
        print('Iniciando diagnóstico de baseline', file=log, flush=True)
        baseline = diagnosticar_baseline(datos, rotaciones, geo, selecciones)
        fig, ax = plt.subplots()
        for d in DELTAS:
            cs = [c for c in baseline['candidatos'] if c['delta'] == d]
            ax.plot(SIGMAS, [np.mean(c['nll_validacion']) for c in cs], marker='o', label=f'δ={d}')
        ax.set(xscale='log', xlabel='σ²', ylabel='NLL validación'); ax.legend(); fig.tight_layout()
        (destino / 'figuras').mkdir(exist_ok=True)
        fig.savefig(destino / 'figuras/etapa2_sigma2_nll.png'); plt.close(fig)
        ajuste = rotaciones['I2']
        assert 'I1' not in ajuste
        norm = P.normalizacion(datos, ajuste)
        y, x = transformar(datos, ajuste, norm)
        idx = np.random.default_rng(0).choice(len(y), 256, replace=False)
        print('Iniciando sobreajuste', file=log, flush=True)
        sobre = sobreajuste(y[idx], x[idx], pos)
        sobre.update(grupos_ajuste=ajuste, validacion_rotacion='I2', indices_frames=idx.tolist(), semilla=0,
                     mascaras_evaluacion='aleatorias, semilla 987')
        salida = {'torch_version': torch.__version__, 'K': 32, 'semilla': 0, 'miembros': 1,
                  'prueba': 'I1', 'entrenamiento_externo': externo, 'rotaciones': rotaciones,
                  'fuga': {'I1_excluido_normalizacion_entrenamiento_seleccion_parada': True,
                           'I1_cargado_antes_decisiones': False}, 'baseline': baseline, 'sobreajuste': sobre}
        if not sobre['superada']:
            salida['estado'] = 'detenido_por_sobreajuste'
            salida['red'] = {'entrenamiento': 'no ejecutado por criterio de parada'}
            print('Sobreajuste no superado; entrenamiento detenido', file=log, flush=True)
        else:
            historias, epocas = {}, []
            for val, grupos in rotaciones.items():
                _, _, ep, hist = entrenar(datos, grupos, val, pos, 50, log)
                historias[val] = hist; epocas.append(ep)
            final = int(np.median(epocas))
            red, norm, _, hist_final = entrenar(datos, externo, None, pos, final, log)
            salida['red'] = {'epocas_elegidas': dict(zip(rotaciones, epocas)), 'epoca_final': final,
                             'rotaciones': historias, 'reentrenamiento': hist_final,
                             'saturacion_sistematica': any(np.mean([h['fraccion_saturada'] for h in hs]) > 0.05 for hs in historias.values()),
                             'criterio_saturacion_sistematica': 'media de fracción saturada > 0.05 en alguna rotación'}
            fig, ax = plt.subplots()
            for val, hs in historias.items():
                ax.plot([h['epoca'] for h in hs], [h['perdida_train'] for h in hs], label=f'{val} train')
                ax.plot([h['epoca'] for h in hs], [h['perdida_val'] for h in hs], linestyle='--', label=f'{val} val')
            ax.set(xlabel='Época', ylabel='Pérdida'); ax.legend(); fig.tight_layout()
            fig.savefig(destino / 'figuras/etapa2_curvas_aprendizaje.png'); plt.close(fig)
            prior, cov = parametros_prior(datos, externo, norm, baseline['delta_elegido'])
            a, offset = sistema_normalizado(geo['A'], norm)
            runs, _ = cargar_runs(root, ['I1'])
            resultados = {}
            for metodo, s in selecciones.items():
                por_run, acumulados = [], {k: [] for k in ('x', 'bm', 'bv', 'rm', 'rv')}
                for run, d in runs['I1']:
                    rm, rv = evaluar_modelo(red, norm, d, s, torch.from_numpy(pos))
                    yn = (d['torso'][s] - norm['y_media'][s, None]) / norm['y_desviacion'][s, None]
                    bm, bv = P.posterior_gaussiano(a[s], yn - offset[s, None], prior, cov, baseline['sigma2_elegido'])
                    bm = bm * norm['x_desviacion'][:, None] + norm['x_media'][:, None]
                    bv = np.broadcast_to(bv[:, None] * norm['x_desviacion'][:, None] ** 2, bm.shape)
                    valores = (d['cage'], bm, bv, rm, rv)
                    for k, v in zip(acumulados, valores): acumulados[k].append(v)
                    por_run.append({'run': run, 'baseline': metricas(bm, bv, d['cage']), 'red': metricas(rm, rv, d['cage'])})
                v = {k: np.concatenate(a, axis=1) for k, a in acumulados.items()}
                resultados[metodo] = {'sensores': s.tolist(), 'por_run': por_run,
                                      'baseline': metricas(v['bm'], v['bv'], v['x']), 'red': metricas(v['rm'], v['rv'], v['x'])}
            piloto = json.loads((destino / 'etapa2_piloto.json').read_text())
            salida['resultados'] = resultados
            salida['comparacion_piloto'] = {m: {'piloto1': piloto['resultados'][m], 'diagnostico': resultados[m]} for m in resultados}
            salida['estado'] = 'completado'
        salida['tiempo_total_s'] = time.perf_counter() - inicio
        salida['memoria_pico_gib'] = comprobar_limites()
        salida_path.write_text(json.dumps(salida, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
        print(f"Estado: {salida['estado']}; tiempo {salida['tiempo_total_s']:.1f} s; memoria {salida['memoria_pico_gib']:.3f} GiB", file=log, flush=True)


if __name__ == '__main__':
    main()
