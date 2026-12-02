"""Genera las tablas del manuscrito (docs/paper_v3) a partir de los resultados registrados.

Cada tabla lee solo JSON/CSV de docs/resultados; no contiene cifras escritas a mano.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTADOS = ROOT / 'docs/resultados'
SALIDA = ROOT / 'docs/paper_v3/tablas'
FIN_FILA = r' \\'
METODOS = [('aleatorio', 'Aleatorio'), ('voronoi', 'Voronoi'), ('dopt', 'D-óptimo'), ('hibrido', 'GeoSel')]
GRUPOS = ('Control', 'I1', 'I2', 'I3')


def numero(valor, decimales=6):
    return f'{float(valor):.{decimales}f}'.replace('.', '{,}')


def signo(valor, decimales=4):
    return ('+' if valor >= 0 else '-') + numero(abs(valor), decimales)


def cientifico(x):
    mantisa, exponente = f'{x:.1e}'.split('e')
    return numero(mantisa, 1) + r'\cdot10^{' + str(int(exponente)) + '}'


def registrar(identificador, valores):
    print(json.dumps({'id': identificador, 'valores': valores}, ensure_ascii=False))


def inicio(caption, label, columnas, extra=''):
    return (r'\begin{table}[!htbp]' + '\n' + r'\centering' + '\n' +
            r'\caption{' + caption + '}\n' + r'\label{tab:' + label + '}\n' +
            extra + r'\begin{tabular}{' + columnas + '}\n' + r'\toprule' + '\n')


def terminar():
    return '\n' + r'\bottomrule' + '\n' + r'\end{tabular}' + '\n' + r'\end{table}' + '\n'


def leer_json(ruta):
    return json.loads((RESULTADOS / ruta).read_text(encoding='utf8'))


def tabla_bem():
    d = leer_json('revision/e4_bem.json')
    m = d['metricas']
    texto = inicio(r'Verificación de la matriz medida $A$ frente a una matriz BEM independiente (bempp-cl).', 'bem', 'lr')
    filas = [r'Métrica & Valor' + FIN_FILA, r'\midrule']
    for clave, etiqueta in [('frobenius_relativo', 'Error relativo de Frobenius'), ('pearson_mediana_filas', 'Correlación mediana por fila')]:
        registrar(clave, [m[clave]])
        filas.append(etiqueta + ' & $' + numero(m[clave], 3) + '$' + FIN_FILA)
    registrar('max_diferencia', [m['max_diferencia']])
    registrar('max_medida', [m['max_medida']])
    filas.append(r'Diferencia máxima entre elementos & $' + numero(m['max_diferencia'], 4) + r'$ (máx.\ $|A| = ' + numero(m['max_medida'], 4) + '$)' + FIN_FILA)
    for clave in ('sumas_filas_medida', 'sumas_filas_independiente'):
        registrar(clave, m[clave])
    filas.append('Suma de filas, medida & $' + numero(sum(m['sumas_filas_medida']) / 2, 3) + '$' + FIN_FILA)
    filas.append('Suma de filas, independiente & entre $' + numero(m['sumas_filas_independiente'][0], 3) + '$ y $' + numero(m['sumas_filas_independiente'][1], 3) + '$' + FIN_FILA)
    texto += '\n'.join(filas) + terminar()
    return texto


def tabla_esferas():
    d = leer_json('revision/e4_bem.json')
    texto = inicio(r'Convergencia del BEM en esferas concéntricas (error relativo).', 'esferas', 'rrr')
    filas = [r'Nodos & Error $\ell=0$ & Error $\ell=1$' + FIN_FILA, r'\midrule']
    for esfera in d['esferas']:
        valores = [esfera['nodes'], esfera['error_l0'], esfera['error_l1']]
        registrar('esfera:' + str(valores[0]), valores)
        filas.append(str(valores[0]) + ' & $' + '$ & $'.join(cientifico(v) for v in valores[1:]) + '$' + FIN_FILA)
    return texto + '\n'.join(filas) + terminar()


def tabla_bem_runs():
    d = leer_json('revision/e4_bem.json')
    texto = inicio(r'Correlación espacial por run de referencia (matriz medida e independiente).', 'bem-runs', 'lrr')
    filas = [r'Run & CC medida & CC independiente' + FIN_FILA, r'\midrule']
    for run, valores in d['runs'].items():
        v = [valores['medida'], valores['independiente']]
        registrar('run:' + run, v)
        filas.append(run.replace('/', ' ') + ' & $' + '$ & $'.join(numero(x, 4) for x in v) + '$' + FIN_FILA)
    return texto + '\n'.join(filas) + terminar()


def tabla_resultados():
    """RE medio entre pliegues para K=16, 32, 64; aleatorio con 20 semillas, NSGA-II con 5 semillas, arreglo completo."""
    comp = leer_json('comparacion_completa.json')['resultados']
    e1 = leer_json('revision/e1_nsga2_vs_completo.json')
    filas = [r'Selector & $K=16$ & $K=32$ & $K=64$' + FIN_FILA, r'\midrule']
    for metodo, nombre in METODOS:
        valores = []
        for K in (16, 32, 64):
            v = float(np.mean([r['principal']['re'] for r in comp if r['K'] == K and r['metodo'] == metodo]))
            registrar(f'{metodo}:{K}', [v])
            valores.append('$' + numero(v, 3) + '$')
        filas.append(nombre + ' & ' + ' & '.join(valores) + FIN_FILA)
    filas.append(r'\midrule')
    valores = []
    for K in (16, 32, 64):
        v = float(e1[f'K{K}_media_entre_semillas'])
        registrar(f'nsga2:{K}', [v])
        valores.append('$' + numero(v, 3) + '$')
    filas.append('NSGA-II (con datos de entrenamiento; 5 semillas) & ' + ' & '.join(valores) + FIN_FILA)
    v = float(e1['base192_media'])
    registrar('completo:192', [v])
    filas.append(r'Arreglo completo, $K=192$ & \multicolumn{3}{c}{$' + numero(v, 3) + '$}' + FIN_FILA)
    return inicio(r'RE medio entre los cuatro pliegues. Aleatorio: media de 20 semillas. NSGA-II: media de cinco semillas, con presupuesto máximo $K$ (la selección puede usar menos electrodos).', 'resultados', 'lccc') + '\n'.join(filas) + terminar()


def tabla_perdidas():
    """Pérdida informativa: RE medio entre pliegues, intacto y tras perder una fracción p de los sensores."""
    e2 = leer_json('revision/e2_perdidas.json')
    tasas = ['0.1', '0.2', '0.3', '0.4']
    encabezado = r'Selector & Intacto & ' + ' & '.join(f'$p={numero(t, 1)}$' for t in tasas)
    filas = [encabezado + FIN_FILA, r'\midrule']
    for indice, K in enumerate(('16', '32', '64')):
        if indice:
            filas.append(r'\midrule')
        for metodo, nombre in [('hibrido', 'GeoSel'), ('aleatorio', 'Aleatorio'), ('voronoi', 'Voronoi'), ('dopt', 'D-óptimo')]:
            r = e2['resultados'][K][metodo]
            intacto = float(np.mean(r['intacto']))
            tras = [float(np.mean(r['perdida_informativa'][t])) for t in tasas]
            registrar(f'perdida:{K}:{metodo}', [intacto, *tras])
            celdas = ['$' + numero(intacto, 3) + '$'] + ['$' + numero(v, 3) + '$' for v in tras]
            filas.append(f'{nombre} ($K={K}$) & ' + ' & '.join(celdas) + FIN_FILA)
    caption = (r'Pérdida informativa: RE medio entre los cuatro pliegues, intacto y tras perder una fracción $p$ de los $K$ sensores '
               r'(retirando los de mayor apalancamiento ridge; $n=\operatorname{round}(pK)$ sensores).')
    return inicio(caption, 'perdidas', 'lrrrrr', '\\small\n') + '\n'.join(filas) + terminar()


def tabla_geometria():
    """Cobertura y fill distance con K=32: media y rango entre subconjuntos (unidades de la malla)."""
    with (RESULTADOS / 'geometria/validacion/unidades.csv').open(encoding='utf8') as f:
        filas_csv = [r for r in csv.DictReader(f) if r['K'] == '32']

    def resumen(metodo, campo):
        vals = [float(r[campo]) for r in filas_csv if r['metodo'] == metodo]
        registrar(f'geometria:{metodo}:{campo}', [len(vals), float(np.mean(vals)), min(vals), max(vals)])
        if len(vals) == 1:
            return '$' + numero(vals[0], 1) + '$'
        return '$' + numero(np.mean(vals), 1) + r'$ ($' + numero(min(vals), 1) + r'$--$' + numero(max(vals), 1) + '$)'

    def n(metodo):
        return str(sum(1 for r in filas_csv if r['metodo'] == metodo))

    orden = [('voronoi', 'Voronoi'), ('hibrido', 'GeoSel'), ('aleatorio', 'Aleatorio'), ('dopt', 'D-óptimo'), ('nsga2', 'NSGA-II (con datos de entrenamiento)')]
    filas = [r'Método & $n$ & Cobertura media & Fill distance' + FIN_FILA, r'\midrule']
    for metodo, nombre in orden:
        filas.append(f'{nombre} & {n(metodo)} & {resumen(metodo, "cobertura_media")} & {resumen(metodo, "fill_distance")}' + FIN_FILA)
    caption = (r'Cobertura del torso con $K=32$ electrodos, en unidades de la malla. Cobertura media: distancia geodésica media de los nodos al electrodo más cercano; '
               r'fill distance: distancia máxima. Menor es mejor. Entre paréntesis, rango entre subconjuntos. $n$ es el número de subconjuntos: aleatorio, 20 semillas; '
               r'NSGA-II, 5 semillas por 4 pliegues; los demás son deterministas.')
    return inicio(caption, 'geometria', 'lrrr') + '\n'.join(filas) + terminar()


def tabla_regularizacion():
    """Ablación A: RE con el lambda individual de cada selección frente a un lambda común por pliegue."""
    a = leer_json('revision/a_lambda_comun.json')
    filas = [r'Selector & $K$ & RE individual & RE común & Diferencia' + FIN_FILA, r'\midrule']
    for indice, K in enumerate(('16', '32', '64')):
        if indice:
            filas.append(r'\midrule')
        for metodo, nombre in METODOS:
            pf = a['por_pliegue'][K][metodo]
            ind = float(np.mean([pf[f]['re_individual'] for f in GRUPOS]))
            com = float(np.mean([pf[f]['re_comun'] for f in GRUPOS]))
            registrar(f'A:{K}:{metodo}', [ind, com, com - ind])
            filas.append(f'{nombre} & {K} & ${numero(ind, 3)}$ & ${numero(com, 3)}$ & ${signo(com - ind, 3)}$' + FIN_FILA)
    lam = a['lambda_comun']
    texto_lambda = ', '.join(f'{f}: ${cientifico(lam[f])}$' for f in GRUPOS)
    caption = (r'Ablación A: RE medio entre pliegues con $\lambda$ individual frente a un $\lambda$ común por pliegue (' + texto_lambda +
               r'), elegido con los tres grupos de entrenamiento y el arreglo completo.')
    return inicio(caption, 'regularizacion', 'llrrr', '\\small\n') + '\n'.join(filas) + terminar()


def tabla_perdida_geodesica():
    """Ablación B: exceso de RE de la pérdida contigua frente a la aleatoria de igual tamaño."""
    b = leer_json('revision/b_perdida_geodesica.json')
    filas = [r'$K$ & $p$ & ' + ' & '.join(nombre for _, nombre in METODOS) + FIN_FILA, r'\midrule']
    registrar_datos = {}
    for K in ('16', '32', '64'):
        for p in ('0.1', '0.2'):
            celdas = []
            for metodo, _ in METODOS:
                d = b['decision'][K][p][metodo]
                exceso = d['exceso_medio']
                positivos = d['pliegues_positivos']
                registrar_datos[f'{K}:{p}:{metodo}'] = [exceso, positivos]
                celdas.append('$' + signo(exceso) + '$ (' + str(positivos) + '/4)')
            registrar(f'B:{K}:{p}', [registrar_datos[f'{K}:{p}:{m}'] for m, _ in METODOS])
            filas.append(f'{K} & {numero(p, 1)} & ' + ' & '.join(celdas) + FIN_FILA)
    caption = (r'Ablación B: exceso de RE medio entre pliegues de la pérdida contigua frente a una pérdida aleatoria del mismo número de sensores '
               r'(positivo: la pérdida geodésica daña más). Entre paréntesis, pliegues con exceso positivo. Selector aleatorio: 5 semillas. '
               r'')
    return inicio(caption, 'perdida-geodesica', 'rr' + 'r' * len(METODOS), '\\small\n') + '\n'.join(filas) + terminar()


def tabla_calibracion():
    d = leer_json('revision/e3_calibracion.json')
    prueba = d['prueba_externa']
    if (prueba['grupo'], prueba['K'], prueba['semilla']) != ('I1', 32, 0):
        raise ValueError('La prueba externa no corresponde a I1, K=32 y semilla 0')
    texto = inicio(r'Calibración corregida en I1, $K=32$, semilla 0: cobertura media entre runs [IC95 percentil bootstrap por runs] / puntuación de intervalo (IS).', 'calibracion', 'llccc', '\\scriptsize\n\\setlength{\\tabcolsep}{3pt}\n')
    filas = [r'Nivel & Método & Gaussiano & Escala & Conformal' + FIN_FILA, r'\midrule']
    for nivel in ('50', '90', '95'):
        if nivel != '50':
            filas.append(r'\midrule')
        for metodo, nombre in METODOS:
            celdas = []
            for intervalo in ('gaussiano', 'escala', 'conformal'):
                v = prueba['agregados'][metodo][nivel][intervalo]['corregido']['media_runs']
                ci = d['bootstrap']['ic95_percentil'][metodo][nivel][intervalo].get('cobertura')
                valores = [v['cobertura'], *(ci or []), v['is']]
                registrar(f'{metodo}:{nivel}:{intervalo}', valores)
                celda = numero(v['cobertura'], 3)
                if ci is not None:
                    celda += r'\;[' + '; '.join(numero(x, 3) for x in ci) + ']'
                celdas.append('$' + celda + ' / ' + numero(v['is'], 3) + '$')
            filas.append(nivel + r'\% & ' + nombre + ' & ' + ' & '.join(celdas) + FIN_FILA)
    return texto + '\n'.join(filas) + terminar()


GENERADORES = [
    ('tabla_bem.tex', tabla_bem),
    ('tabla_esferas.tex', tabla_esferas),
    ('tabla_bem_runs.tex', tabla_bem_runs),
    ('tabla_resultados.tex', tabla_resultados),
    ('tabla_perdidas.tex', tabla_perdidas),
    ('tabla_geometria.tex', tabla_geometria),
    ('tabla_regularizacion.tex', tabla_regularizacion),
    ('tabla_perdida_geodesica.tex', tabla_perdida_geodesica),
    ('tabla_calibracion.tex', tabla_calibracion),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=SALIDA)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for nombre, generar in GENERADORES:
        (args.output_dir / nombre).write_text(generar(), encoding='utf8')
        print(f'escrita {args.output_dir / nombre}', file=sys.stderr)


if __name__ == '__main__':
    main()
