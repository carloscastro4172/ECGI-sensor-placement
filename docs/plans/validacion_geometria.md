# Plan: validación geométrica con semillas, pliegues y sensibilidad

Fecha: 2026-12-01. Nivel: 3 (diseño crítico: decisiones fijadas antes de calcular, validación estadística, revisión de controles). Análisis post hoc, sin datos de prueba ni reentrenamiento.

## Problema

El análisis actual usa una sola corrida por método (semilla 0 de NSGA-II, un subconjunto por pliegue) y una sola escala de radio. Sin variabilidad ni sensibilidad no se puede afirmar que NSGA-II sea geométricamente peor, ni cuánto. Hay que medir con varias semillas y pliegues, con intervalos, y comprobar que las conclusiones no dependen de un parámetro arbitrario.

## Datos (ya en disco; no reentrenar)

- NSGA-II, 2 objetivos, semillas 0–4: `docs/resultados/nsga2_historia/2obj_s{0..4}.npz`. Clave `X_<pliegue>` (frente final, bool 192 por individuo) y `F_<pliegue>` (objetivos por generación). Para cada semilla y pliegue, el subconjunto de K es el individuo del frente final con menor RE de entrenamiento y con K' ≤ K. El RE de entrenamiento se obtiene de `F`; verificar que coincide con `nsga2_piloto.json` para la semilla 0.
- Aleatorio: semillas 0–19 con `seleccionar('aleatorio', ..., seed=s)`.
- Voronoi, D-óptimo e híbrido: deterministas; una unidad cada uno (sin varianza).
- Malla: `tools/correr_tikhonov_ponderado.py::malla_torso`, electrodos `geometria_electrodos`, distancias geodésicas `distancias_a_vertices`.
- Métricas existentes: `tools/geometria_electrodos.py` (cobertura, fill, separación, vecino, CV, W1, volumen).

## Métricas (fijadas ahora)

Las siete de `metricas.csv` más dos nuevas, definidas aquí antes de calcular:
- **Distancia de forma**: normalizar la covarianza 3D de los puntos de S y de los 192 electrodos por su traza; distancia de Frobenius entre ambas.
- **Cobertura a radio r**: fracción de nodos del torso cuya distancia **geodésica** al electrodo más cercano de S es ≤ r. Radio fijado: r = 10 % de la distancia geodésica máxima entre nodos del torso (diámetro geodésico, calculado una vez). Se reporta también r = 5 % y 15 % como sensibilidad.

Métricas primarias (decididas antes de ver resultados): cobertura geodésica media, fill distance geodésica y distancia de forma, todas en K=32. Las demás son secundarias.

## Unidades de análisis

- Aleatorio: 20 unidades (semillas 0–19), K ∈ {16, 32, 64}.
- NSGA-II: 20 unidades (5 semillas × 4 pliegues), K ∈ {16, 32, 64}.
- Voronoi, D-óptimo, híbrido: 1 unidad cada uno y K.

## Validación estadística

1. Media y intervalo de bootstrap al 95 % (10 000 remuestreos) por método, K y métrica, sobre las unidades.
2. Razón NSGA-II/híbrido con intervalo de bootstrap: el híbrido tiene una sola unidad, así que su variabilidad es cero; el intervalo refleja solo la variabilidad de NSGA-II. Reportarlo así, sin inventar varianza para el híbrido.
3. Percentil de cada método dentro de la distribución de aleatorio (20 semillas): cuántas semillas aleatorias superan la métrica del método (o quedan por debajo, según la dirección).
4. Sin p-valores: las unidades de NSGA-II no son independientes (comparten semilla o pliegue). Reportar intervalos.

## Regla de decisión (fijada ahora; sustituye a la de 1,10 de la fase anterior, que se mantiene como referencia)

Para K=32, con las tres métricas primarias y la razón NSGA-II/híbrido (sentido: mayor = peor en forma y en distancias; mayor = mejor en cobertura, así que se invierte la razón):
- **No comparable** si, para al menos una métrica primaria, el límite inferior del intervalo de la peor razón supera 1,10.
- **Comparable** si, para las tres, el intervalo queda dentro de [0,90; 1,10].
- **Indeterminado** en cualquier otro caso.

Se reporta el resultado con esta regla literal. Si el resultado es "indeterminado", no se cambia la regla después.

## Controles de validez

- **Invariancia por etiqueta**: permutar los índices de electrodos no cambia ninguna métrica (test con una permutación aleatoria).
- **Caso trivial (corregido el 2026-12-01)**: la versión original esperaba fill distance = 0 con S = los 192 electrodos. Ese valor es incorrecto: la fill distance mide el máximo sobre los 771 nodos, y 579 de ellos no son electrodos. Controles correctos: (a) con S = los 771 nodos, fill distance = 0; (b) con S = los 192 electrodos, distancia de forma = 0; (c) con S = los 192 electrodos, fill distance geodésica reproducible por un cálculo independiente (la primera ejecución dio 206,22 mm, a verificar).
  Enmienda: cambia solo el valor esperado del control, no la definición de la métrica ni la regla de decisión. Motivo: el control fallido se detectó antes de calcular ningún resultado.
- **Reproducibilidad**: recalcular Voronoi, D-óptimo e híbrido con K=32 y comparar con `manifiesto.json` (con λ0 del protocolo, `||A||_F²/192`; el híbrido ya coincide, según el agente anterior). Recalcular NSGA-II semilla 0 desde `X_*` y comparar con los índices de `manifiesto.json` y con `nsga2_piloto.json`.
- **Controles discriminativos (enmienda 2026-12-01, sustituye al control de contención)**: el control original exigía que los métodos quedaran dentro del rango aleatorio. Eso no es un criterio de validez: un selector que reparte mejor debe caer fuera de ese rango. Falló con el híbrido (vecino medio 60,995 mm, fuera de [40,664; 56,669]), y Dijkstra confirmó el valor. Se registra como fallo del control original, no del cálculo.
  - (i) Negativo: selector agrupado. Los 32 electrodos más cercanos, por distancia geodésica, al electrodo de índice 0 (tanque). Debe puntuar peor que la media aleatoria en cobertura geodésica media y en cobertura a radio r. Criterio: distancia media de cobertura del agrupado > media aleatoria, y cobertura a r del agrupado < media aleatoria.
  - (ii) Positivo: Voronoi geodésico (k-centros, punto más lejano). Debe puntuar mejor que la media aleatoria en fill distance geodésica. Criterio: fill distance de Voronoi < media aleatoria.
  - Estos criterios se fijan aquí, antes de calcular la regla de decisión. Ninguno depende de los valores del híbrido ni de NSGA-II.
- **Sensibilidad**: repetir todo con r ∈ {5 %, 10 %, 15 %} y con distancia euclídea en lugar de geodésica para la cobertura. La conclusión principal debe mantenerse en todas las variantes, o se reporta que no.

## Salidas

En `docs/resultados/geometria/validacion/`:
- `unidades.csv`: una fila por unidad (método, K, pliegue, semilla y todas las métricas).
- `resumen.csv`: media e IC95 por método, K y métrica; razones NSGA-II/híbrido con IC95; percentiles dentro de aleatorio.
- `sensibilidad.csv`: resultados con r y distancia alternativas.
- `verificacion.json`: resultados de los controles (pasa/no pasa y valores).
- `decision.json`: aplicación literal de la regla de decisión.
- Figuras: `F5_distribuciones.png/pdf` (puntos por unidad con IC; aleatorio como banda) y `F6_sensibilidad.png/pdf`.
- `manifiesto.json` actualizado con los hashes de los `.npz` y de `nsga2_piloto.json`.

## Tareas

1. Cargar las 20 unidades de NSGA-II desde los `.npz` y verificar la semilla 0 contra `nsga2_piloto.json`.
2. Implementar las dos métricas nuevas y los controles de validez; los controles deben pasar antes de calcular resultados.
3. Calcular unidades, resumen, percentiles, sensibilidad y decisión.
4. Generar F5 y F6 con matplotlib (las mallas no cambian).
5. Escribir `verificacion.json` y `decision.json`.

## Criterios de aceptación

- Todos los controles de validez pasan, o el fallo queda reportado con su causa.
- La regla de decisión se aplica literalmente y el resultado queda en `decision.json`.
- Ninguna métrica usa datos de prueba ni reentrena.
- Las cifras del resumen se pueden regenerar con un solo comando.

## Riesgos

- NSGA-II tiene 5 semillas: la variabilidad entre semillas puede ser pequeña, y el IC puede ser estrecho sin que eso signifique robustez.
- El híbrido y Voronoi son una unidad cada uno: su comparación no tiene varianza propia.
- El resultado es post hoc y de un solo tanque y un solo corazón.

## Formato de resultado de Codex

ESTADO (COMPLETADO / PARCIAL / BLOQUEADO), ARCHIVOS, PRUEBAS (aprobadas / fallidas / omitidas, con los controles), CAMBIOS, RIESGOS (aplicación literal de la regla con cifras), PENDIENTES. Máximo 12 líneas.
