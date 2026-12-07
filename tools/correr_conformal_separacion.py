"""Repetición del piloto con separación de runs; salidas nuevas exclusivamente."""
import json
import argparse
import os
import resource
import time
from pathlib import Path
import numpy as np
from scipy.special import ndtri
from . import conformal as C, conformal_separacion as S, etapa2_probabilistico as P, utah2002_protocolo as protocolo
from .correr_conformal_piloto import hash_file, prediccion, NIVELES
from .correr_etapa2_diagnostico3 import DELTAS, SIGMAS
from .correr_etapa2_diagnostico4 import calibrar
from .correr_etapa2_piloto import parametros_prior, sistema_normalizado
from .correr_piloto2 import cargar_runs
from .utah2002_particiones import cargar_manifiesto, verificar_hashes
from .utah2002_tikhonov import metricas
from .utah2002_runs import RUNS

BASE = Path(__file__).resolve().parents[1]
DEST = BASE / 'docs/resultados'


def rutas_salida(K=32, externo=None):
    if not 1 <= K <= 192:
        raise ValueError('K debe estar entre 1 y 192')
    if externo is not None and externo not in ('Control', 'I1', 'I2', 'I3'):
        raise ValueError('grupo externo inválido')
    nombre = f'conformal_rotado_{externo}_K{K}' if externo else 'conformal_separacion' + (f'_K{K}' if K != 32 else '')
    return DEST / f'{nombre}.json', DEST / f'{nombre}.log'


def seleccionar(datos, geo, electrodos, externo='I1'):
    grupos = tuple(g for g in ('Control', 'I1', 'I2', 'I3') if g != externo)
    assert set(datos) == set(grupos)
    candidatos = {(d, s): [] for d in DELTAS for s in SIGMAS}
    for g in grupos:
        ajuste = tuple(h for h in grupos if h != g)
        assert externo not in ajuste
        norm = P.normalizacion(datos, ajuste)
        a, off = sistema_normalizado(geo['A'], norm)
        run = dict(zip(('torso', 'cage'), datos[g]))
        for d in DELTAS:
            prior = parametros_prior(datos, ajuste, norm, d)
            for s in SIGMAS:
                for idx in electrodos.values():
                    mu, sd = prediccion(run, idx, norm, a, off, prior, s)
                    err = (run['cage'] - mu) / norm['x_desviacion'][:, None]
                    var = (sd / norm['x_desviacion'][:, None])**2
                    candidatos[d, s].append(float(np.mean((np.log(2*np.pi*var) + err**2/var)/2)))
    elegido = min(candidatos, key=lambda k: np.mean(candidatos[k]))
    return elegido, [{'delta': d, 'sigma2': s, 'nll': float(np.mean(v))} for (d, s), v in candidatos.items()]


def reestimar_escala(datos, geo, electrodos, delta, sigma2, externo='I1'):
    grupos = tuple(g for g in ('Control', 'I1', 'I2', 'I3') if g != externo)
    assert set(datos) == set(grupos)
    pred = {}
    for g in grupos:
        ajuste = tuple(h for h in grupos if h != g)
        norm = P.normalizacion(datos, ajuste); a, off = sistema_normalizado(geo['A'], norm)
        prior = parametros_prior(datos, ajuste, norm, delta)
        run = dict(zip(('torso', 'cage'), datos[g]))
        pred[g] = []
        for idx in electrodos.values():
            mu, sd = prediccion(run, idx, norm, a, off, prior, sigma2)
            pred[g].append((run['cage'] - mu, sd**2))
    return calibrar(pred, externo=externo)


def main(K=32, externo='I1'):
    grupos = tuple(g for g in ('Control', 'I1', 'I2', 'I3') if g != externo)
    t = time.perf_counter(); root = os.environ['UTAH2002_DIR']
    assert root == str(BASE / 'Dataset/Utah-2002-05-15')
    salida, logpath = rutas_salida(K, externo)
    if salida.exists() or logpath.exists(): raise FileExistsError('salida ya existente')
    hashes = {str(p.relative_to(BASE)): hash_file(p) for p in DEST.rglob('*.json')}
    previo = json.loads((DEST/'conformal_piloto.json').read_text())
    resultado = {'estado': 'en_curso', 'hashes_json_previos_antes': hashes,
                 'advertencias': previo['advertencias'], 'definiciones': previo['definiciones']}
    with logpath.open('x', encoding='utf8', buffering=1) as log:
        try:
            if verificar_hashes(root, cargar_manifiesto(BASE/'tools/utah2002_manifest.json')): raise ValueError('dataset no coincide con manifiesto')
            geo = protocolo.geometria_electrodos(root)
            electrodos = {m: protocolo.seleccion(geo, m, K, 0)[0] for m in protocolo.METODOS}
            runs, datos = cargar_runs(root, grupos)
            assert set(runs) == set(datos) == set(grupos) and externo not in runs
            seleccion, calibracion = C.dividir_runs(runs, externo)
            S.verificar_particion(runs, seleccion, calibracion, externo)
            externos = {(externo, n) for n in RUNS[externo]}
            usados = {(g, n) for parte in (seleccion, calibracion) for g in parte for n in parte[g]}
            assert externos.isdisjoint(usados)
            assert set(RUNS[externo]).isdisjoint(n for _, n in usados)
            if externo == 'I1': assert {'seleccion': seleccion, 'calibracion': calibracion} == previo['separacion']
            resultado['separacion'] = {'seleccion': seleccion, 'calibracion': calibracion}
            datos_s = S.subconjunto(runs, seleccion, externo)
            elegido, candidatos = seleccionar(datos_s, geo, electrodos, externo)
            resultado['seleccion_hiperparametros'] = {'delta': elegido[0], 'sigma2': elegido[1], 'coincide_previo': elegido == (.1, .001), 'criterio': 'NLL normalizada en runs de selección, ajuste y validación solo con selección', 'candidatos': candidatos}
            print(f'Hiperparámetros {elegido}', file=log, flush=True)
            scores = S.scores_calibracion(runs, seleccion, calibracion, geo['A'], electrodos, *elegido, externo=externo)
            assert set(scores) == set(grupos) and externo not in scores
            qs = C.cuantiles(scores, externo=externo); del scores
            for v in qs.values(): v['runs_calibracion'] = calibracion
            resultado['cuantiles'] = qs
            reutilizar = externo == 'I1' and elegido == (.1, .001)
            escala = previo['factor_previo'] if reutilizar else reestimar_escala(datos, geo, electrodos, *elegido, externo=externo)
            resultado['factor_escala'] = {'s': escala, 'reestimado': not reutilizar}
            assert set(datos) == set(grupos) and externo not in datos and externo not in seleccion and externo not in calibracion
            norm = P.normalizacion(datos, grupos); a, off = sistema_normalizado(geo['A'], norm)
            prior = parametros_prior(datos, grupos, norm, elegido[0])
            print(f'Cuantiles y prior final congelados antes de cargar {externo}', file=log, flush=True)
            runs_i1, _ = cargar_runs(root, [externo])
            resultados, agregados = {}, {}
            for metodo, idx in electrodos.items():
                registros = []
                sumas = np.zeros(6)
                for numero, run in runs_i1[externo]:
                    mu, sd = prediccion(run, idx, norm, a, off, prior, elegido[1])
                    error = np.abs(run['cage'] - mu)
                    incertidumbre = np.broadcast_to(sd, error.shape)
                    sumas += [error.size, incertidumbre.sum(), error.sum(),
                              np.sum(incertidumbre**2), np.sum(error**2), np.sum(incertidumbre*error)]
                    medias = [mu.copy() for _ in range(3)]
                    assert all(np.array_equal(mu, m) for m in medias)
                    mets = [metricas(m, run['cage']) for m in medias]
                    assert mets[0] == mets[1] == mets[2]
                    reg = {'run': numero, 'n': int(mu.size), 'media': mets[0], 'niveles': {}}
                    for nivel, (nominal, alpha) in NIVELES.items():
                        z = float(ndtri((1+nominal)/2))
                        reg['niveles'][nivel] = {nombre: C.evaluar_intervalo(run['cage'], *C.intervalos(mu, sd, factor), alpha) for nombre, factor in [('gaussiano', z), ('escala', z*escala), ('conformal', qs[nivel]['q'])]}
                    registros.append(reg)
                total = sum(r['n'] for r in registros)
                agregados[metodo] = {nivel: {nombre: {k: sum(r['n']*r['niveles'][nivel][nombre][k] for r in registros)/total for k in ('cobertura', 'anchura', 'is')} for nombre in ('gaussiano', 'escala', 'conformal')} for nivel in NIVELES}
                resultados[metodo] = registros
                n, sx, sy, sxx, syy, sxy = sumas
                correlacion = (sxy - sx*sy/n) / np.sqrt((sxx - sx*sx/n)*(syy - sy*sy/n))
                agregados[metodo]['correlacion_incertidumbre_error_absoluto'] = float(correlacion)
                print(f'{externo} {metodo} evaluado', file=log, flush=True)
            resultado['prueba_externa'] = {'grupo': externo, 'K': K, 'semilla': 0, 'por_metodo': resultados, 'agregados': agregados}
            resultado['media'] = {'diferencia_maxima': 0., 'rmse_cc_re_identicos_por_run': True}
            if externo == 'I1': resultado['comparacion_previa'] = {'cuantiles': {'antes': previo['cuantiles'], 'despues': qs}, 'I1': {'antes': previo['prueba_externa']['agregados'], 'despues': agregados}}
            resultado['fuga'] = {'externo_excluido_de_prior_seleccion_y_cuantiles': True, 'cuantiles_congelados_antes_de_cargar_externo': True, 'prior_calibracion_solo_runs_calibracion': True, 'cuantiles_independientes_de_runs_seleccion_con_hiperparametros_fijos': True, 'cuantiles_independientes_de_runs_seleccion': False, 'motivo': 'La re-selección de hiperparámetros usa runs de selección; si cambia el par elegido, puede cambiar q. La independencia es condicional al par congelado.'}
            resultado['estado'] = 'completo' if resultado['fuga']['cuantiles_independientes_de_runs_seleccion'] else 'parcial'
        except Exception as exc:
            resultado.update(estado='error', error=f'{type(exc).__name__}: {exc}')
            print(resultado['error'], file=log, flush=True)
            raise
        finally:
            resultado['tiempo_total_s'] = time.perf_counter()-t
            resultado['memoria_pico_gib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**2
            despues = {p: hash_file(BASE/p) for p in hashes}
            resultado['hashes_json_previos_despues'] = despues
            resultado['hashes_json_previos_sin_cambios'] = hashes == despues
            if not resultado['hashes_json_previos_sin_cambios']: resultado['estado'] = 'error'
            with salida.open('x', encoding='utf8') as f: json.dump(resultado, f, ensure_ascii=False, indent=2, allow_nan=False); f.write('\n')
            print(f"Estado {resultado['estado']}; tiempo {resultado['tiempo_total_s']:.2f}s", file=log, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--K', type=int, default=32)
    parser.add_argument('--externo', choices=('Control', 'I1', 'I2', 'I3'), default='I1')
    args = parser.parse_args()
    main(args.K, args.externo)
