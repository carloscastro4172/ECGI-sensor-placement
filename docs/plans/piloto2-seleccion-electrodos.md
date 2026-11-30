# Piloto 2: baseline K=192, ampliación de λ y resultados por run

> Para Codex. Implementar sobre el código existente. No hacer commits. No modificar `Dataset/`, `Papers/` ni `docs/resultados/piloto_seleccion.json`.

**Goal:** repetir el piloto de selección de electrodos con (a) baseline completo K=192, (b) malla de λ ampliada con una regla determinista, (c) resultados individuales por run y fold, (d) diferencias pareadas entre métodos, (e) verificación del D-óptimo. El experimento completo NO se ejecuta.

**Architecture:** `tools/utah2002_protocolo.py` (protocolo), `tools/seleccion_electrodos.py` (selectores), `tools/utah2002_particiones.py` (manifiesto congelado, `tools/utah2002_manifest.json`). Reutilizar `tools/utah2002_tikhonov.py` (`_factor`, `_reconstruir`, `metricas`). No duplicar funciones.

**Tech Stack:** Python 3, numpy, scipy, pytest. Sin dependencias nuevas.

## Restricciones globales

- Ruta del dataset solo por `UTAH2002_DIR`. Nunca en código ni en planes.
- No usar señales ni grupos de prueba para elegir electrodos, λ ni λ₀.
- `λ` de Tikhonov y `λ₀` del D-óptimo son parámetros distintos. `λ₀` se fija por la regla ya implementada (energía media por sensor) y no se ajusta.
- Los selectores no reciben datos. No cambiarlo.
- No modificar la definición del D-óptimo ni del híbrido por su resultado en RE.
- El primer piloto se conserva: escribir en un archivo nuevo.

## Tarea 1: baseline K=192

- `seleccion` para K=192 devuelve los 192 índices (independiente del método y de la semilla). Calcular una sola vez por fold y reutilizarlo.
- Registrar método = `completo`, K = 192, seed = 0.
- Mismas pérdidas de electrodos y mismo protocolo de λ que los demás.
- Criterio de aceptación: el RE de K=192 se obtiene con el mismo código de `evaluar_pliegue`, sin rama especial.

## Tarea 2: regla determinista de ampliación de λ

- Malla inicial: `logspace(-6, 1, 36)` (ya en `LAMBDAS`).
- **Regla:** tras la selección de λ por validación interna, si para CUALQUIER combinación (fold, método, K, semilla) λ* = mínimo de la malla, extender la malla a `logspace(-8, 1, 46)` (misma densidad: 6 puntos por década) y repetir la selección de λ de TODAS las combinaciones con la nueva malla. La regla se aplica una sola vez, de forma global, no por configuración.
- Registrar en el JSON de salida: malla usada, bandera `ampliacion_aplicada`, y número de combinaciones que tocaron el borde.
- La selección sigue usando solo grupos de entrenamiento externos del pliegue (ver `evaluar_pliegue`).
- Criterio de aceptación: ninguna referencia a `grupo_prueba` en la selección de λ; test de no dependencia (ya existe `test_lambda_no_depende_de_los_datos_del_grupo_de_prueba`) sigue pasando.

## Tarea 3: resultados por run y fold

- Para cada fold externo, reconstruir cada run del grupo de prueba por separado con el λ* del fold y calcular `rmse`, `cc`, `re` por run.
- Mantener las métricas agregadas (concatenando frames del grupo) como ya existen.
- Guardar en el JSON: `por_run: [{run, rmse, cc, re, n_frames}]`.
- Agregados por (método, K): media, desviación estándar y mínimo/máximo sobre folds; para aleatorio, además sobre semillas.

## Tarea 4: diferencias pareadas

- Para cada par de métodos y K, y para cada fold: diferencia de RE (método A − método B), con el mismo fold y, en aleatorio, la media sobre semillas.
- Reportar: media de la diferencia, mínimo, máximo y número de folds donde A es mejor.
- No calcular p-valores ni afirmar significancia. Texto explícito: "4 grupos, sin inferencia estadística".

## Tarea 5: verificación del D-óptimo

Añadir pruebas (no cambiar la definición):
1. Telescopia: `sum(ganancias) == logdet(λ₀ I + A_S^T A_S) − logdet(λ₀ I)` con tolerancia 1e-8 relativa.
2. Cota de Nemhauser para greedy en instancia pequeña (n = 10, m = 6, K = 3): `f(greedy) ≥ (1 − 1/e) · f(óptimo)`, donde f(S) = logdet(λ₀ I + A_S^T A_S) − logdet(λ₀ I), y el óptimo se calcula por fuerza bruta sobre todos los subconjuntos de tamaño K.
3. Ganancias no crecientes (ya existe) y equivalencia con referencia (ya existe).

## Tarea 6: pérdidas de electrodos con λ fijo

- Mantener `perdida_aleatoria` (p = 0.1, 0.2, semilla 12345) y `perdida_informativa` (apalancamiento ridge dentro de S, λ₀).
- Registrar `n_sensores` efectivo después de cada pérdida (ya existe en `evaluar_con`; verificar que aparece en el JSON).
- Mantener λ* del fold; no reajustar λ tras la pérdida.

## Tarea 7: no fuga entre pliegues

- Test: los runs de entrenamiento, validación interna y prueba de cada fold son disjuntos por run.
- Test: no hay pares de runs con correlación > 0.99 entre grupos distintos (el mismo cálculo de la comprobación previa; registrar el máximo cruzado en el JSON como dato informativo, no como criterio).
- Test: manifiesto verificado por hashes (ya existe).

## Tarea 8: salida y ejecución

- Script de ejecución: `tools/correr_piloto2.py` (o equivalente), que escribe `docs/resultados/piloto2_seleccion.json`.
- Configuración: folds = 4 (leave-one-group-out), K ∈ {16, 32, 192}, métodos aleatorio (semillas 0, 1, 2), voronoi, dopt, hibrido. K=192 se calcula una vez por fold.
- Ejecutar en segundo plano; el tiempo esperado es ~10 minutos.
- No ejecutar la comparación completa.

## Criterios de aceptación

- `pytest tests/` pasa (salvo las pruebas que requieren datos de otro dataset, que ya están fuera de alcance).
- `docs/resultados/piloto2_seleccion.json` existe; `docs/resultados/piloto_seleccion.json` sin cambios (comparar hash antes y después).
- El JSON contiene: `ampliacion_aplicada`, `malla_lambda`, `por_run`, `n_sensores` tras pérdidas, configuración K=192.
- La tabla del piloto 1 y del piloto 2 puede generarse desde los JSON sin recalcular.

## Riesgos

- La regla de ampliación se activa por observación de λ* en validación; se registra para que sea auditable.
- K=192 con pérdidas usa la misma regla de pérdida; cualquier diferencia respecto a K<192 es efecto del número de sensores, no de un método.
- Cuatro grupos del mismo experimento: resultados indicativos, no inferencia.
- Tiempo de cómputo: el piloto 1 tardó 546 s; el piloto 2 añade K=192 y malla más grande.

## Formato del resultado (Codex)

ESTADO: COMPLETADO / PARCIAL / BLOQUEADO
ARCHIVOS: [modificados/creados]
PRUEBAS: [aprobadas, fallidas, omitidas]
CAMBIOS: [resumen breve]
RIESGOS: [relevantes]
PENDIENTES: [no resueltos]
