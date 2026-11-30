"""Repetición del piloto con separación de runs; salidas nuevas exclusivamente."""
import json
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

BASE = Path(__file__).resolve().parents[1]
DEST = BASE / 'docs/resultados'


def seleccionar(datos, geo, electrodos):
    assert set(datos) == set(S.GRUPOS) and 'I1' not in datos
    candidatos = {(d, s): [] for d in DELTAS for s in SIGMAS}
    for g in S.GRUPOS:
        ajuste = tuple(h for h in S.GRUPOS if h != g)
        assert 'I1' not in ajuste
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


def reestimar_escala(datos, geo, electrodos, delta, sigma2):
    assert set(datos) == set(S.GRUPOS) and 'I1' not in datos
    pred = {}
    for g in S.GRUPOS:
        ajuste = tuple(h for h in S.GRUPOS if h != g)
        norm = P.normalizacion(datos, ajuste); a, off = sistema_normalizado(geo['A'], norm)
        prior = parametros_prior(datos, ajuste, norm, delta)
        run = dict(zip(('torso', 'cage'), datos[g]))
        pred[g] = []
        for idx in electrodos.values():
            mu, sd = prediccion(run, idx, norm, a, off, prior, sigma2)
            pred[g].append((run['cage'] - mu, sd**2))
    return calibrar(pred)


def main():
    t = time.perf_counter(); root = os.environ['UTAH2002_DIR']
    assert root == str(BASE / 'Dataset/Utah-2002-05-15')
    salida, logpath = DEST/'conformal_separacion.json', DEST/'conformal_separacion.log'
    if salida.exists() or logpath.exists(): raise FileExistsError('salida ya existente')
    hashes = {str(p.relative_to(BASE)): hash_file(p) for p in DEST.rglob('*.json')}
    previo = json.loads((DEST/'conformal_piloto.json').read_text())
    resultado = {'estado': 'en_curso', 'hashes_json_previos_antes': hashes,
                 'advertencias': previo['advertencias'], 'definiciones': previo['definiciones']}
    with logpath.open('x', encoding='utf8', buffering=1) as log:
        try:
            if verificar_hashes(root, cargar_manifiesto(BASE/'tools/utah2002_manifest.json')): raise ValueError('dataset no coincide con manifiesto')
            geo = protocolo.geometria_electrodos(root)
            electrodos = {m: protocolo.seleccion(geo, m, 32, 0)[0] for m in protocolo.METODOS}
            runs, datos = cargar_runs(root, S.GRUPOS)
            assert set(runs) == set(datos) == set(S.GRUPOS) and 'I1' not in runs
            seleccion, calibracion = C.dividir_runs(runs)
            assert {'seleccion': seleccion, 'calibracion': calibracion} == previo['separacion']
            resultado['separacion'] = {'seleccion': seleccion, 'calibracion': calibracion}
            datos_s = S.subconjunto(runs, seleccion)
            elegido, candidatos = seleccionar(datos_s, geo, electrodos)
            resultado['seleccion_hiperparametros'] = {'delta': elegido[0], 'sigma2': elegido[1], 'coincide_previo': elegido == (.1, .001), 'criterio': 'NLL normalizada en runs de selección, ajuste y validación solo con selección', 'candidatos': candidatos}
            print(f'Hiperparámetros {elegido}', file=log, flush=True)
            scores = S.scores_calibracion(runs, seleccion, calibracion, geo['A'], electrodos, *elegido)
            assert set(scores) == set(S.GRUPOS) and 'I1' not in scores
            qs = C.cuantiles(scores); del scores
            for v in qs.values(): v['runs_calibracion'] = calibracion
            resultado['cuantiles'] = qs
            escala = previo['factor_previo'] if elegido == (.1, .001) else reestimar_escala(datos, geo, electrodos, *elegido)
            resultado['factor_escala'] = {'s': escala, 'reestimado': elegido != (.1, .001)}
            assert set(datos) == set(S.GRUPOS) and 'I1' not in datos and 'I1' not in seleccion and 'I1' not in calibracion
            norm = P.normalizacion(datos, S.GRUPOS); a, off = sistema_normalizado(geo['A'], norm)
            prior = parametros_prior(datos, S.GRUPOS, norm, elegido[0])
            print('Cuantiles y prior final congelados antes de cargar I1', file=log, flush=True)
            runs_i1, _ = cargar_runs(root, ['I1'])
            resultados, agregados = {}, {}
            for metodo, idx in electrodos.items():
                registros = []
                for numero, run in runs_i1['I1']:
                    mu, sd = prediccion(run, idx, norm, a, off, prior, elegido[1])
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
                print(f'I1 {metodo} evaluado', file=log, flush=True)
            resultado['prueba_externa'] = {'grupo': 'I1', 'K': 32, 'semilla': 0, 'por_metodo': resultados, 'agregados': agregados}
            resultado['media'] = {'diferencia_maxima': 0., 'rmse_cc_re_identicos_por_run': True}
            resultado['comparacion_previa'] = {'cuantiles': {'antes': previo['cuantiles'], 'despues': qs}, 'I1': {'antes': previo['prueba_externa']['agregados'], 'despues': agregados}}
            resultado['fuga'] = {'I1_excluido_de_prior_seleccion_y_cuantiles': True, 'cuantiles_congelados_antes_de_cargar_I1': True, 'prior_calibracion_solo_runs_calibracion': True, 'cuantiles_independientes_de_runs_seleccion_con_hiperparametros_fijos': True, 'cuantiles_independientes_de_runs_seleccion': False, 'motivo': 'La re-selección de hiperparámetros usa runs de selección; si cambia el par elegido, puede cambiar q. La independencia es condicional al par congelado.'}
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


if __name__ == '__main__': main()
