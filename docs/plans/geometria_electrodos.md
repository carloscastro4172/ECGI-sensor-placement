# Plan: geometría de los subconjuntos de electrodos (NSGA-II frente a Voronoi, híbrido, D-óptimo)

Fecha: 2026-12-01. Nivel: 2 (intermedio). Análisis post hoc, sin entrenar nada y sin etiquetas de prueba.

## Problema

El paper compara selectores por error relativo (RE) en el grupo de prueba. NSGA-II gana en RE, pero no sabemos si sus electrodos cubren la geometría del torso igual de bien que Voronoi o el híbrido. Si NSGA-II concentra electrodos en una zona, su ventaja podría depender de este corazón y no generalizar a otra geometría. Hay que medirlo y mostrarlo.

## Qué NO hacer

- No usar RE, CC ni ninguna etiqueta de prueba para calcular geometría.
- No recalcular los frentes de NSGA-II: leer los índices guardados en `docs/resultados/nsga2_*.json`.
- No modificar `Papers/`, no hacer commit, no tocar `secciones/02b_trabajos_relacionados.tex` ni `declaraciones.tex` (cambios del usuario).

## Decisión fijada antes de calcular (no ajustar después)

Con K=32 y promedio sobre los 4 pliegues, NSGA-II se considera **geométricamente comparable** al híbrido si:
- la cobertura media y la cobertura máxima (fill distance) son ≤ 1,10 veces las del híbrido, y
- el CV de áreas de Voronoi es ≤ 1,10 veces el del híbrido.

Si no se cumple, la recomendación es añadir un objetivo geométrico al NSGA-II (cobertura), no descartarlo. Si se cumple, NSGA-II se mantiene como referencia principal. Reportar el resultado con estos criterios literalmente, sin reinterpretarlos.

## Geometría y métricas

- Malla de análisis: torso cerrado `Dataset/Utah-2002-05-15/Meshes/tank_771_closed.mat` (771 nodos, 1538 caras). Los 192 electrodos son nodos de esta malla (verificado en el paper); confirmar el mapeo desde `tank_192.mat` antes de usarlo.
- Distancia: geodésica sobre las aristas de la malla (`tools/seleccion_electrodos.py::distancias_geodesicas`).
- Métricas para cada subconjunto S (|S|=K):
  1. Cobertura media: media sobre los 771 nodos de min_{s∈S} d(v,s).
  2. Fill distance: máximo sobre los 771 nodos de min_{s∈S} d(v,s).
  3. Separación mínima: min_{s≠s'∈S} d(s,s').
  4. Vecino más cercano medio dentro de S.
  5. CV de áreas de celdas de Voronoi geodésicas (áreas con `area_vertices`).
  6. Fidelidad de distancias: Wasserstein-1 entre la distribución de d(s,s') de pares de S y la de los 192 electrodos, dividida por la media de esta última. (Reemplaza un stress de distancias, que sería circular porque ambas usan la misma métrica.)
  7. Razón de volumen de la envolvente convexa de S frente a la del torso cerrado.
- Selectores y K: Voronoi, D-óptimo, híbrido (deterministas, con `seleccionar`) y aleatorio (promedio de semillas 0–19). NSGA-II: un subconjunto por pliegue y por K ∈ {16, 32, 64}, tomado del individuo del frente con menor RE de entrenamiento y K' ≤ K (la misma regla que en el paper, leída de `nsga2_piloto.json`).
- Calidad de malla (gmsh): para la superficie del torso y la jaula, mínimo y medio de la calidad de elemento (SICN o gamma) y número de triángulos.

## Figuras (gmsh para renderizar)

- **F1, construcción y mallado**: torso cerrado y jaula (599 nodos) con triangulación visible, coloreado por calidad de elemento, con los 192 electrodos marcados.
- **F2, celdas de Voronoi geodésicas con K=32**: cuatro paneles (aleatorio semilla 0, Voronoi, D-óptimo, híbrido) sobre el torso, coloreado por celda, electrodos marcados.
- **F3, NSGA-II frente al híbrido con K=32**: 2×4 paneles, fila superior híbrido, fila inferior NSGA-II, columnas = pliegues de prueba (los subconjuntos de NSGA-II cambian por pliegue).
- **F4, métricas**: tabla o gráfico de barras de las siete métricas por método y K.

Usar gmsh para malla y render. Si gmsh no puede exportar PNG en esta máquina, usar matplotlib con la misma malla y decirlo explícitamente.

**Precondición**: el módulo `gmsh` de Python falla con `libGLU.so.1 no encontrado`. Se requiere `sudo apt install -y libglu1-mesa` (lo ejecuta el usuario). Las métricas (tareas 1–3) no dependen de esto; las figuras sí. Si la librería sigue sin estar disponible, reportarlo y dejar las figuras pendientes en vez de inventar un render.

## Trazabilidad

Crear `docs/resultados/geometria/manifiesto.json` con una entrada por subconjunto:
método, K, pliegue (o `geom` si no depende del pliegue), semilla, índices ordenados (0–191), archivo y clave de origen (JSON y campo), SHA-256 de `tank_771_closed.mat`, `BEM_forward_transformation_measured_surface.mat` y del JSON de NSGA-II usado, hash del commit actual y fecha.

Métricas en `docs/resultados/geometria/metricas.csv`, una fila por método × K × pliegue.

**Prueba de reproducibilidad**: recalcular el híbrido con K=32 y comparar sus índices con los que usa `tools/correr_nsga2.py` o `comparacion_completa.json`. Si no coinciden, reportarlo y no seguir con esa comparación hasta resolverlo.

## Tareas

1. Confirmar el mapeo de los 192 electrodos a nodos de la malla cerrada y la prueba de reproducibilidad del híbrido.
2. Calcular las siete métricas y la calidad de malla. Guardar `metricas.csv` y `manifiesto.json`.
3. Aplicar la regla de decisión fijada arriba y reportar el resultado.
4. Generar F1–F4 con gmsh (o el fallback indicado).
5. Verificar: el CSV tiene todas las combinaciones; los índices de NSGA-II cumplen |S| ≤ K y están en 0–191; las figuras existen en png y pdf.

## Criterios de aceptación

- `metricas.csv` y `manifiesto.json` existen, con hashes y origen de cada subconjunto.
- La regla de decisión se aplica tal como está escrita, con las cifras del CSV.
- Las figuras se renderizan con gmsh, o el fallback queda declarado en el resultado.
- Ninguna métrica usa datos de prueba.

## Riesgos

- Falta `libGLU` para gmsh: bloquea solo las figuras.
- Los subconjuntos de NSGA-II vienen de un solo seed (0) por pliegue: la conclusión es sobre esa corrida.
- El análisis es post hoc: se reporta como tal, no como resultado confirmatorio.
- La geometría es de un solo corazón y un solo tanque; no generaliza a Utah-10-03-02 (no está en disco).

## Formato de resultado de Codex

ESTADO (COMPLETADO / PARCIAL / BLOQUEADO), ARCHIVOS, PRUEBAS (aprobadas / fallidas / omitidas), CAMBIOS, RIESGOS, PENDIENTES. Máximo 10 líneas.
