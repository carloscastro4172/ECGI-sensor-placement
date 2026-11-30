"""Piloto LOGO: ejecutar con UTAH2002_DIR y PyTorch CPU disponibles."""
import json
import os
import resource
import time
from pathlib import Path

import numpy as np

from . import etapa2_probabilistico as P
from . import utah2002_protocolo as protocolo
from .correr_piloto2 import cargar_runs
from .utah2002_io import load_geometria
from .utah2002_particiones import cargar_manifiesto, pliegues, verificar_hashes

BATCH = 32
MAX_EPOCAS = 50
PACIENCIA = 5
DELTAS = (0.001, 0.01, 0.1)
RUIDOS = (0.01, 0.1, 1.0)


def comprobar_limites(inicio=None):
    memoria = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2
    if memoria > 4:
        raise RuntimeError(f'memoria pico {memoria:.3f} GiB supera 4 GiB')
    if inicio is not None and time.perf_counter() - inicio > 30:
        raise RuntimeError(f'época supera 30 s: {time.perf_counter() - inicio:.2f} s')
    return memoria


def transformar(datos, grupos, norm):
    y, x = (np.concatenate([datos[g][i] for g in grupos], axis=1).T for i in (0, 1))
    return (np.asarray((y - norm['y_media']) / norm['y_desviacion'], dtype=np.float32),
            np.asarray((x - norm['x_media']) / norm['x_desviacion'], dtype=np.float32))


def entrenamiento(datos, grupos, validacion, posicion, epocas, log):
    import torch
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    norm = P.normalizacion(datos, grupos)
    y, x = transformar(datos, grupos, norm)
    if validacion:
        vy, vx = transformar(datos, [validacion], norm)
    red = P.modelo()
    optimizador = torch.optim.Adam(red.parameters(), lr=0.001)
    pos = torch.as_tensor(posicion, dtype=torch.float32)
    mejor, elegida, sin_mejora = float('inf'), 0, 0
    tiempos = []
    for epoca in range(epocas):
        inicio = time.perf_counter()
        red.train()
        for indices in np.array_split(rng.permutation(len(y)), int(np.ceil(len(y) / BATCH))):
            comprobar_limites(inicio)
            m = torch.from_numpy(P.mascaras(len(indices), rng))
            mu, lv = red(torch.from_numpy(y[indices]), m, pos)
            loss = P.perdida(torch.from_numpy(x[indices]), mu, lv)
            if not torch.isfinite(loss):
                raise RuntimeError('pérdida no finita')
            optimizador.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(red.parameters(), 5, error_if_nonfinite=True)
            optimizador.step()
        if validacion:
            red.eval()
            acumulado = 0.0
            rng_val = np.random.default_rng(987)
            with torch.no_grad():
                for i in range(0, len(vy), BATCH):
                    comprobar_limites(inicio)
                    mu, lv = red(torch.from_numpy(vy[i:i+BATCH]), torch.from_numpy(P.mascaras(len(vy[i:i+BATCH]), rng_val)), pos)
                    valor = P.perdida(torch.from_numpy(vx[i:i+BATCH]), mu, lv)
                    if not torch.isfinite(valor):
                        raise RuntimeError('validación no finita')
                    acumulado += valor.item() * len(vy[i:i+BATCH])
            perdida_val = acumulado / len(vy)
            if perdida_val < mejor:
                mejor, elegida, sin_mejora = perdida_val, epoca + 1, 0
            else:
                sin_mejora += 1
        tiempos.append(time.perf_counter() - inicio)
        print(f'época {epoca + 1}: {tiempos[-1]:.3f} s, memoria {comprobar_limites():.3f} GiB', file=log, flush=True)
        comprobar_limites(inicio)
        if validacion and sin_mejora >= PACIENCIA:
            break
    return red, norm, elegida if validacion else epocas, tiempos


def parametros_prior(datos, grupos, norm, delta):
    _, x = transformar(datos, grupos, norm)
    media = x.mean(axis=0, dtype=np.float64)
    cov = np.cov(x, rowvar=False) + delta * np.eye(x.shape[1])
    return media, cov


def sistema_normalizado(a, norm):
    # y~ = (A diag(sx) x~ + A mx - my) / sy.
    escala = norm['y_desviacion']
    return a * norm['x_desviacion'][None, :] / escala[:, None], (a @ norm['x_media'] - norm['y_media']) / escala


def evaluar_modelo(red, norm, datos_run, seleccion, pos):
    import torch
    y = ((datos_run['torso'].T - norm['y_media']) / norm['y_desviacion']).astype(np.float32)
    mascara = np.zeros((BATCH, 192), np.float32)
    mascara[:, seleccion] = 1
    medias, varianzas = [], []
    red.eval()
    with torch.no_grad():
        for i in range(0, len(y), BATCH):
            comprobar_limites()
            mu, lv = red(torch.from_numpy(y[i:i+BATCH]), torch.from_numpy(mascara[:len(y[i:i+BATCH])]), pos)
            medias.append(mu.numpy())
            varianzas.append(np.exp(lv.numpy()))
    mu = np.concatenate(medias).T * norm['x_desviacion'][:, None] + norm['x_media'][:, None]
    var = np.concatenate(varianzas).T * norm['x_desviacion'][:, None] ** 2
    return mu, var


def main():
    import torch
    torch.set_num_threads(1)
    inicio_total = time.perf_counter()
    root = os.environ['UTAH2002_DIR']
    base = Path(__file__).resolve().parents[1]
    destino = base / 'docs/resultados'
    with (destino / 'etapa2_piloto.log').open('w', encoding='utf-8', buffering=1) as log:
        try:
            manifiesto = cargar_manifiesto(base / 'tools/utah2002_manifest.json')
            if verificar_hashes(root, manifiesto):
                raise ValueError('el dataset no coincide con el manifiesto')
            fold = pliegues(manifiesto['grupos'])['I1']
            externo = fold['entrenamiento']
            interno = fold['interno']['I2']
            ajuste = interno['ajuste']
            assert set(ajuste) == {'Control', 'I3'} and set(externo) == {'Control', 'I2', 'I3'}
            geo = protocolo.geometria_electrodos(root)
            posiciones = np.asarray(load_geometria(root)['tank_192']['pts'], float).T
            posiciones = (posiciones - posiciones.mean(axis=0)) / posiciones.std(axis=0)
            runs, datos = cargar_runs(root, externo)
            comprobar_limites()
            selecciones = {metodo: protocolo.seleccion(geo, metodo, 32, 0)[0] for metodo in protocolo.METODOS}
            _, norm_i, elegida, tiempos_i = entrenamiento(datos, ajuste, 'I2', posiciones, MAX_EPOCAS, log)
            red, norm, _, tiempos_f = entrenamiento(datos, externo, None, posiciones, elegida, log)
            # La validación elige una única pareja para las cuatro máscaras, por NLL media.
            a_i, offset_i = sistema_normalizado(geo['A'], norm_i)
            yv, xv = transformar(datos, ['I2'], norm_i)
            candidatos = []
            for delta in DELTAS:
                prior, cov = parametros_prior(datos, ajuste, norm_i, delta)
                for ruido in RUIDOS:
                    perdidas = []
                    for s in selecciones.values():
                        mu, var = P.posterior_gaussiano(a_i[s], yv[:, s].T - offset_i[s, None], prior, cov, ruido)
                        perdidas.append(np.mean((np.log(var[:, None]) + (xv.T - mu) ** 2 / var[:, None]) / 2))
                    candidatos.append((float(np.mean(perdidas)), delta, ruido))
                    comprobar_limites()
            _, delta, ruido = min(candidatos)
            prior, cov = parametros_prior(datos, externo, norm, delta)
            a, offset = sistema_normalizado(geo['A'], norm)
            runs_prueba, _ = cargar_runs(root, ['I1'])
            pos = torch.as_tensor(posiciones, dtype=torch.float32)
            resultados = {}
            for metodo, s in selecciones.items():
                por_run = []
                acumulados = {'x': [], 'red_mu': [], 'red_var': [], 'baseline_mu': [], 'baseline_var': []}
                for run, d in runs_prueba['I1']:
                    mu, var = evaluar_modelo(red, norm, d, s, pos)
                    yn = (d['torso'][s] - norm['y_media'][s, None]) / norm['y_desviacion'][s, None]
                    bm, bv = P.posterior_gaussiano(a[s], yn - offset[s, None], prior, cov, ruido)
                    bm = bm * norm['x_desviacion'][:, None] + norm['x_media'][:, None]
                    bv = np.broadcast_to(bv[:, None] * norm['x_desviacion'][:, None] ** 2, bm.shape)
                    x = d['cage']
                    por_run.append({'run': run, 'red': P.metricas_probabilisticas(mu, var, x),
                                    'baseline': P.metricas_probabilisticas(bm, bv, x)})
                    for clave, valor in zip(acumulados, (x, mu, var, bm, bv)):
                        acumulados[clave].append(valor)
                v = {k: np.concatenate(v, axis=1) for k, v in acumulados.items()}
                resultados[metodo] = {'sensores': s.tolist(), 'por_run': por_run,
                    'red': P.metricas_probabilisticas(v['red_mu'], v['red_var'], v['x']),
                    'varianza_aleatoria_media': float(v['red_var'].mean()),
                    'baseline': P.metricas_probabilisticas(v['baseline_mu'], v['baseline_var'], v['x']),
                    'dispersion_entre_miembros': 'no aplica (M=1)'}
            salida = {'torch_version': torch.__version__, 'K': 32, 'semilla': 0, 'miembros': 1,
                'prueba': 'I1', 'entrenamiento_externo': externo, 'entrenamiento_interno': ajuste,
                'validacion_interna': 'I2', 'normalizacion_grupos': externo,
                'fuga': {'prueba_fuera_entrenamiento': 'I1' not in externo,
                         'prueba_fuera_validacion': interno['validacion'] != 'I1',
                         'prueba_fuera_normalizacion': 'I1' not in externo},
                'normalizacion': {k: v.tolist() for k, v in norm.items()},
                'epocas_elegidas': elegida, 'tiempos_epocas_validacion': tiempos_i,
                'tiempos_epocas_reentrenamiento': tiempos_f, 'tiempo_entrenamiento_s': sum(tiempos_i) + sum(tiempos_f), 'delta': delta, 'sigma2': ruido,
                'malla_delta': DELTAS, 'malla_sigma2': RUIDOS, 'resultados': resultados,
                'tiempo_total_s': time.perf_counter() - inicio_total, 'memoria_pico_gib': comprobar_limites()}
            (destino / 'etapa2_piloto.json').write_text(json.dumps(salida, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
            print(f"completado: {salida['tiempo_total_s']:.2f} s", file=log)
        except Exception as exc:
            print(f'ERROR: {exc}', file=log, flush=True)
            raise


if __name__ == '__main__':
    main()
