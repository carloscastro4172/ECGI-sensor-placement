"""E3: calibración sobre I1 con intervalo score corregido y bootstrap por run."""
import json
import os
from pathlib import Path

import numpy as np
from scipy.special import ndtri

from . import conformal as C, conformal_separacion as S, etapa2_probabilistico as P
from . import utah2002_protocolo as protocolo
from .correr_conformal_piloto import hash_file, prediccion
from .correr_conformal_separacion import seleccionar, reestimar_escala
from .correr_etapa2_piloto import parametros_prior, sistema_normalizado
from .correr_piloto2 import cargar_runs
from .utah2002_particiones import cargar_manifiesto, verificar_hashes
from .utah2002_tikhonov import metricas

BASE = Path(__file__).resolve().parents[1]
NIVELES = {'50': .5, '90': .9, '95': .95}
TIPOS = ('gaussiano', 'escala', 'conformal')


def alpha_nominal(nivel):
    return 1 - nivel


def main():
    root = os.environ['UTAH2002_DIR']
    salida = BASE / 'docs/resultados/revision/e3_calibracion.json'
    if salida.exists():
        raise FileExistsError(salida)
    referencia = json.loads((BASE / 'docs/resultados/conformal_separacion.json').read_text())
    if verificar_hashes(root, cargar_manifiesto(BASE / 'tools/utah2002_manifest.json')):
        raise ValueError('Dataset no coincide con manifiesto')
    geo = protocolo.geometria_electrodos(root)
    electrodos = {m: protocolo.seleccion(geo, m, 32, 0)[0] for m in protocolo.METODOS}
    runs, datos = cargar_runs(root, S.GRUPOS)
    seleccion_runs, calibracion = C.dividir_runs(runs)
    separacion = {'seleccion': seleccion_runs, 'calibracion': calibracion}
    if separacion != referencia['separacion']:
        raise ValueError('La separación difiere de la referencia')
    elegido, candidatos = seleccionar(S.subconjunto(runs, seleccion_runs), geo, electrodos)
    escala = referencia['factor_escala']['s'] if elegido == (.1, .001) else reestimar_escala(datos, geo, electrodos, *elegido)
    if elegido == (.1, .001) and not np.isclose(escala, .933254300796991, rtol=0, atol=1e-12):
        raise ValueError('Factor de escala no coincide con referencia')
    print(f'Hiperparámetros: {elegido}; factor: {escala}', flush=True)
    scores = S.scores_calibracion(runs, seleccion_runs, calibracion, geo['A'], electrodos, *elegido)
    qs = C.cuantiles(scores)
    del scores
    for nivel in NIVELES:
        if not np.isclose(qs[nivel]['q'], referencia['cuantiles'][nivel]['q'], rtol=0, atol=1e-6):
            raise ValueError(f'Cuantil {nivel} no reproduce la referencia: {qs[nivel]} frente a {referencia["cuantiles"][nivel]}')
    norm = P.normalizacion(datos, S.GRUPOS)
    a, off = sistema_normalizado(geo['A'], norm)
    prior = parametros_prior(datos, S.GRUPOS, norm, elegido[0])
    runs_i1, _ = cargar_runs(root, ['I1'])
    if len(runs_i1['I1']) != 10:
        raise ValueError('Se esperaban 10 runs de I1')
    registros, agregados, bootstrap = {}, {}, {}
    rng = np.random.default_rng(2024)
    muestras = rng.integers(0, 10, size=(2000, 10))
    for metodo, indices in electrodos.items():
        registros[metodo] = []
        for numero, run in runs_i1['I1']:
            mu, sd = prediccion(run, indices, norm, a, off, prior, elegido[1])
            reg = {'run': numero, 'n': int(mu.size), 'media': metricas(mu, run['cage']), 'niveles': {}}
            for nivel, nominal in NIVELES.items():
                z = float(ndtri((1 + nominal) / 2))
                reg['niveles'][nivel] = {}
                for tipo, factor in zip(TIPOS, (z, z * escala, qs[nivel]['q'])):
                    limites = C.intervalos(mu, sd, factor)
                    corregido = C.evaluar_intervalo(run['cage'], *limites, alpha_nominal(nominal))
                    original = C.evaluar_intervalo(run['cage'], *limites, .2 if nivel == '50' else alpha_nominal(nominal))
                    reg['niveles'][nivel][tipo] = {'corregido': corregido, 'original_alpha_0.2_para_50': original}
            registros[metodo].append(reg)
        agregados[metodo], bootstrap[metodo] = {}, {}
        for nivel in NIVELES:
            agregados[metodo][nivel], bootstrap[metodo][nivel] = {}, {}
            for tipo in TIPOS:
                agregados[metodo][nivel][tipo] = {}
                for alpha in ('corregido', 'original_alpha_0.2_para_50'):
                    resultados = [r['niveles'][nivel][tipo][alpha] for r in registros[metodo]]
                    pesos = np.array([r['n'] for r in registros[metodo]])
                    agregados[metodo][nivel][tipo][alpha] = {
                        modo: {k: float(np.average([r[k] for r in resultados], weights=pesos if modo == 'ponderado_nodos_frame' else None)) for k in ('cobertura', 'anchura', 'is')}
                        for modo in ('ponderado_nodos_frame', 'media_runs')}
                bootstrap[metodo][nivel][tipo] = {}
                for k in ('cobertura', 'anchura'):
                    valores = np.array([r['niveles'][nivel][tipo]['corregido'][k] for r in registros[metodo]])
                    bootstrap[metodo][nivel][tipo][k] = np.percentile(valores[muestras].mean(axis=1), [2.5, 97.5]).tolist()
                if nivel in ('90', '95'):
                    anterior = referencia['prueba_externa']['agregados'][metodo][nivel][tipo]
                    actual = agregados[metodo][nivel][tipo]['original_alpha_0.2_para_50']['ponderado_nodos_frame']
                    for k in ('cobertura', 'anchura'):
                        if not np.isclose(actual[k], anterior[k], atol=1e-6, rtol=0):
                            raise ValueError(f'Discrepancia {metodo} {nivel} {tipo} {k}: {actual[k]} vs {anterior[k]}')
        print(f'I1 {metodo} evaluado; comparación con referencia correcta', flush=True)
    decisiones = {}
    for nivel, nominal in NIVELES.items():
        decisiones[nivel] = {}
        for metodo in electrodos:
            decisiones[nivel][metodo] = {}
            for tipo in TIPOS:
                cobertura = agregados[metodo][nivel][tipo]['corregido']['media_runs']['cobertura']
                ic = bootstrap[metodo][nivel][tipo]['cobertura']
                decisiones[nivel][metodo][tipo] = 'calibrado' if abs(cobertura - nominal) <= .05 and ic[0] <= nominal <= ic[1] else 'no calibrado'
    mejores = {}
    for nivel, nominal in NIVELES.items():
        metodo, tipo = min(((m, t) for m in electrodos for t in TIPOS), key=lambda par: abs(agregados[par[0]][nivel][par[1]]['corregido']['media_runs']['cobertura'] - nominal))
        mejores[nivel] = {'metodo': metodo, 'intervalo': tipo, 'veredicto': decisiones[nivel][metodo][tipo]}
    resultado = {'separacion': separacion, 'seleccion_hiperparametros': {'delta': elegido[0], 'sigma2': elegido[1], 'coincide_previo': elegido == (.1, .001), 'candidatos': candidatos},
                 'factor_escala': {'s': escala, 'reestimado': elegido != (.1, .001)}, 'cuantiles': qs,
                 'prueba_externa': {'grupo': 'I1', 'K': 32, 'semilla': 0, 'por_metodo': registros, 'agregados': agregados},
                 'bootstrap': {'unidad': 'run', 'estadistico': 'media simple entre runs', 'remuestreos': 2000, 'semilla': 2024, 'ic95_percentil': bootstrap},
                 'decision': {'regla_mejor': 'menor distancia absoluta entre cobertura media por run y nominal, entre selectores e intervalos; desempate por orden de protocolo y tipo', 'por_metodo_y_intervalo': decisiones, 'mejor_por_nivel': mejores},
                 'comparacion_referencia': {'separacion_coincide': True, 'cuantiles_tolerancia_1e-6': True, 'cobertura_y_anchura_90_95_todos_los_metodos_tolerancia_1e-6': True},
                 'limitaciones': ['El predictor de calibración usa dos grupos y la mitad de los runs; el de I1 usa tres grupos y todos los runs.', 'Los frames de un run están correlacionados y existe cambio de distribución entre grupos; no se garantiza intercambiabilidad.'],
                 'sha256': {str(p.relative_to(BASE)): hash_file(p) for p in (Path(__file__).resolve(), BASE / 'docs/plans/revision_experimentos.md')}}
    salida.parent.mkdir(parents=True, exist_ok=True)
    with salida.open('x', encoding='utf8') as f:
        json.dump(resultado, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')
    print(f'Resultado escrito: {salida}', flush=True)


if __name__ == '__main__':
    main()
