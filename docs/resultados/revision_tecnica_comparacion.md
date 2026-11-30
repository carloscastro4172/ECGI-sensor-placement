# Revisión técnica de la comparación de selección de electrodos (Utah-2002)

Alcance: código de particiones, regularización, selección, agregación y pruebas de pérdida; reproducibilidad desde los JSON individuales; estabilidad numérica de Tikhonov y del D-óptimo K=16. Sin ejecutar nuevos experimentos. Sin modificar datos ni resultados.

## Hallazgos verificados

| Comprobación | Resultado | Evidencia |
|---|---|---|
| Protocolo congelado vs código actual | Coincide | `comparacion_protocolo.json`: sha256 de 9 archivos de código y del manifiesto igual al actual |
| Protocolo referenciado por resultados | Coincide | `protocolo_sha256` de `comparacion_completa.json` = sha256 del protocolo |
| Agregados reproducibles desde individuales | Sí, exacto | Recalculado con `correr_comparacion.agregados`: medias de RE y 150 pares coinciden |
| Prueba dentro de entrenamiento | 0 casos | 464 configuraciones revisadas |
| Selección independiente del pliegue | Sí | 116 combinaciones (método, K, semilla) con un único conjunto de índices en los 4 pliegues |
| λ* usa solo grupos de entrenamiento | Sí | `elegir_lambda_grupos(... grupos_entrenamiento ...)`; prueba `test_lambda_no_depende_de_los_datos_del_grupo_de_prueba` |
| Runs disjuntos entre ajuste, validación y prueba | Sí | `test_runs_disjuntos_en_pliegues` |
| Duplicados exactos entre runs | Ninguno | Hash SHA-256 de las señales de los 29 runs |
| Correlación cruzada máxima entre grupos | 0,844 | Frames iniciales comunes (`piloto2_seleccion.json`, `max_correlacion_cruzada`) |
| Estabilidad numérica de A_S (D-óptimo K=16) | Buena | Singulares de 0,212 a 0,0209; cond ≈ 10 |
| Coincidencia SVD con ecuaciones normales | Sí | Prueba `test_svd_igual_a_ecuaciones_normales` con error relativo acotado por cond·ε |
| Curva RE(λ) del D-óptimo K=16 en I1 | Plana para λ ≤ 1e-6 | RE = 0,7064 para λ = 1e-10, 1e-8 y 1e-6; igual a la pseudoinversa |
| Pruebas automatizadas | 78 pasan, 9 omitidas | Suite completa |

## Interpretación del caso D-óptimo K=16

- **No es inestabilidad numérica.** La matriz A_S es bien condicionada y la solución con λ pequeño coincide con la pseudoinversa.
- **λ* = 1e-10 es un empate.** La curva de error es idéntica en un rango de λ, y `np.argmin` toma el primer mínimo, es decir, el menor λ. El error en ese caso no mejora con más regularización; la regularización ya no influye.
- **Implicación:** el borde inferior de la malla no es un límite que haya cortado una búsqueda con gradiente favorable. Aceptamos el resultado, pero conviene registrarlo como empate y no como "λ quería ser más pequeño".
- **Pendiente de verificación:** la planitud se observó en la curva de prueba del pliegue I1. No se ha comprobado la curva de validación interna de cada pliegue, que es la que decide λ*.

## Problemas de documentación y agregación (sin efecto sobre la conclusión)

1. **K=192 duplicado por método.** Para aleatorio, voronoi, dopt e híbrido, el K=192 es una copia del baseline completo (80 entradas para aleatorio, 4 para cada uno de los otros). Los pares con K=192 son cero por construcción. No deben interpretarse como evidencia.
2. **Desviaciones.** La desviación estándar agregada es entre pliegues, usando la media de semillas por pliegue en el aleatorio. La variación entre semillas no aparece en el JSON agregado; hay que recalcularla desde `resultados` si se necesita.
3. **Marcador `en_borde_inferior`.** Marca 4 configuraciones que son empates, no límites activos. Debe leerse con la nota de arriba.
4. **Nomenclatura de pares.** En `diferencias_pareadas`, `folds_a_gana` lista los pliegues en que A gana según la métrica (RE: menor es mejor; CC: mayor es mejor).

## Pruebas de pérdida de electrodos

Valores medios de 4 pliegues. RE tras la pérdida, y entre paréntesis el incremento respecto al RE inicial sin pérdida. Se mantiene λ* del pliegue.

| K | Método | Aleatoria 10 % (n sensores) | Aleatoria 20 % | Informativa 10 % | Informativa 20 % |
|---|---|---|---|---|---|
| 16 | aleatorio | 0,618 (+0,013), n=14 | 0,627 (+0,022), n=13 | 0,636 (+0,031) | 0,654 (+0,049) |
| 16 | voronoi | 0,575 (+0,006) | 0,657 (+0,087) | 0,588 (+0,019) | 0,593 (+0,023) |
| 16 | dopt | 0,673 (+0,009) | 0,672 (+0,008) | 0,666 (+0,001) | 0,673 (+0,008) |
| 16 | híbrido | 0,603 (+0,020) | 0,623 (+0,040) | 0,590 (+0,007) | 0,596 (+0,013) |
| 32 | aleatorio | 0,538 (+0,009), n=29 | 0,542 (+0,013), n=26 | 0,550 (+0,022) | 0,578 (+0,049) |
| 32 | voronoi | 0,507 (+0,002) | 0,548 (+0,042) | 0,518 (+0,012) | 0,551 (+0,046) |
| 32 | dopt | 0,543 (+0,005) | 0,547 (+0,008) | 0,538 (+0,000) | 0,541 (+0,003) |
| 32 | híbrido | 0,489 (+0,002) | 0,504 (+0,018) | 0,488 (+0,001) | 0,504 (+0,018) |
| 64 | aleatorio | 0,484 (+0,005), n=58 | 0,488 (+0,009), n=51 | 0,491 (+0,012) | 0,521 (+0,042) |
| 64 | voronoi | 0,471 (+0,002) | 0,469 (+0,000) | 0,474 (+0,004) | 0,495 (+0,025) |
| 64 | dopt | 0,478 (+0,015) | 0,464 (+0,001) | 0,465 (+0,002) | 0,466 (+0,003) |
| 64 | híbrido | 0,458 (+0,000) | 0,475 (+0,017) | 0,461 (+0,003) | 0,474 (+0,015) |
| 96 | aleatorio | 0,467 (+0,002), n=86 | 0,470 (+0,005), n=77 | 0,476 (+0,011) | 0,496 (+0,031) |
| 96 | voronoi | 0,465 (+0,003) | 0,461 (+0,000) | 0,471 (+0,009) | 0,490 (+0,028) |
| 96 | dopt | 0,450 (−0,002) | 0,457 (+0,005) | 0,454 (+0,002) | 0,456 (+0,004) |
| 96 | híbrido | 0,463 (+0,003) | 0,461 (+0,001) | 0,467 (+0,007) | 0,478 (+0,018) |

Lectura: el incremento es pequeño para todos los métodos en K ≥ 64. En K=16, Voronoi es el más sensible a la pérdida aleatoria (+0,087) y el D-óptimo, el más estable. Los incrementos negativos y cercanos a cero están dentro del ruido de 4 pliegues.

## Estado del protocolo

- Protocolo congelado: `docs/resultados/comparacion_protocolo.json` y `docs/plans/comparacion-completa-seleccion.md`.
- Cualquier cambio posterior de código altera los hashes registrados; hay que regenerar el protocolo y explicarlo.

## Limitaciones

- Cuatro grupos del mismo corazón. Sin inferencia estadística; los pares son indicativos.
- Los controles y las intervenciones comparten morfología (correlación cruzada hasta 0,844). La separación es por grupo, no por animal, porque hay un solo animal.
- La matriz A tiene un error de aproximadamente 11 % frente a la BEM independiente (Frobenius), que se propaga a todos los resultados.
- Tikhonov no tiene parámetros entrenados más allá de λ; la "validación interna" es la selección de λ sobre grupos de entrenamiento externos.
