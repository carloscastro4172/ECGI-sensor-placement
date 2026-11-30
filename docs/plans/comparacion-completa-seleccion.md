# Comparación completa de selección de electrodos (Utah-2002)

> Para Codex. Protocolo congelado: no cambiar hiperparámetros, particiones, semillas, métricas ni reglas. No hacer commits. No modificar `Dataset/`, `Papers/`, ni los JSON de `docs/resultados/piloto*`. No implementar BEM nuevo ni Deep Ensembles.

**Goal:** ejecutar la comparación completa (K ∈ {16, 32, 64, 96, 192}, 20 semillas aleatorias, cuatro métodos más baseline completo) con protocolo LOGO de cuatro grupos, y producir resultados JSON, tablas, curvas, visualización espacial y pruebas de robustez.

**Reutilizar:** `tools/seleccion_electrodos.py`, `tools/utah2002_protocolo.py`, `tools/utah2002_particiones.py` (manifiesto `tools/utah2002_manifest.json`), `tools/utah2002_tikhonov.py`, `tools/correr_piloto2.py` (como base del script de ejecución), `tools/utah2002_runs.py`. No duplicar funciones.

## Protocolo congelado (parámetros fijos)

| Elemento | Valor |
|---|---|
| Universo de sensores | 192 electrodos del torso |
| Particiones | LOGO externo, 4 grupos (Control, I1, I2, I3); interno LOGO sobre entrenamiento externo |
| K | 16, 32, 64, 96, 192 |
| Semillas aleatorias | 0 … 19 (20) |
| Métodos | aleatorio, voronoi, dopt, hibrido, completo (K=192 una vez por fold) |
| Malla de λ de Tikhonov | `logspace(-10, 1, 67)` (6 puntos por década, ampliación única y final) |
| Regla de λ | λ* = argmin_λ media sobre grupos de entrenamiento externos del pliegue de RE por grupo |
| λ₀ del D-óptimo | `mean_i ||a_i||²` (regla ya implementada); fijo, no ajustado |
| Reconstrucción | SVD de A_S (sin invertir ecuaciones normales) |
| Métricas | RMSE, CC (correlación espacial mediana por instante), RE, por run, grupo, método y K |
| Pérdida aleatoria | p ∈ {0.1, 0.2}, semilla 12345, λ* fijo |
| Pérdida informativa | p ∈ {0.1, 0.2}, apalancamiento ridge dentro de S con λ₀, λ* fijo |

**Regla de λ:** si λ* queda en el límite inferior de la malla, se registra en el JSON (`en_borde_inferior: true`). No se hacen ampliaciones automáticas adicionales.

## Tareas

### T1. Congelar el protocolo
- Generar `docs/resultados/comparacion_protocolo.json` con: parámetros de la tabla, versión del manifiesto (sha256 de `tools/utah2002_manifest.json`), sha256 de cada archivo de código relevante, lista de semillas, malla de λ.
- Escribir el hash de este protocolo en el JSON de resultados.

### T2. Ampliación de λ
- Cambiar la malla de `LAMBDAS` a `logspace(-10, 1, 67)` en `tools/utah2002_protocolo.py` para TODOS los métodos y K, sin regla condicional. Eliminar la ampliación condicional del piloto 2 solo si no afecta a los resultados del piloto 2 (los JSON del piloto no se regeneran).
- Test: la malla tiene 67 valores, mínimo 1e-10, máximo 10.

### T3. Reconstrucción
- Usar SVD (`_factor`, `_reconstruir`) en toda la ruta. Verificar con `reconstruir_normal` en pruebas, no en producción.
- Precalcular U^T Y por fold y por grupo, y reutilizarlo en todos los λ para acelerar la selección (sin cambiar resultados). Verificar igualdad numérica con la ruta anterior en una prueba.

### T4. Ejecución
- Script `tools/correr_comparacion.py` que:
  1. verifica el manifiesto por hashes;
  2. calcula el baseline completo una vez por fold;
  3. para cada fold, método, K y semilla: selecciona, elige λ* con validación interna, evalúa el grupo de prueba por run, aplica pérdidas;
  4. guarda `docs/resultados/comparacion_completa.json` (no sobrescribe los piloto).
- Guardar índices seleccionados por método, K y semilla (para la visualización).
- Medir tiempos de selección y de reconstrucción por configuración.
- Ejecutar en segundo plano y escribir progreso en un log en `docs/resultados/comparacion_completa.log`.

### T5. Agregados y diferencias
- Por (método, K): media, desviación estándar, mín y máx sobre folds; para aleatorio, además sobre semillas (media de semillas por fold, luego sobre folds).
- Diferencias pareadas por fold: Voronoi, D-óptimo y baseline completo frente a cada método, por K. Reportar media, mín, máx y folds donde A gana. No calcular p-valores.
- Marcar en el JSON las configuraciones con λ* en el borde inferior.

### T6. Figuras
- `docs/resultados/figuras/rendimiento_vs_K.png`: RE, CC y RMSE frente a K, por método, con banda de desviación; línea horizontal del baseline completo.
- `docs/resultados/figuras/posiciones_K32.png`: posiciones de los 192 electrodos (`tank_192.pts`) con los seleccionados para K=32 por método (una subfigura por método, fold 0 o semilla 0 según corresponda; indicar cuál en el título).
- Usar matplotlib con backend Agg. No duplicar estilos.

### T7. Pruebas
- Pruebas existentes deben seguir pasando.
- Nuevas: malla 67 valores; SVD vs normal en la ruta de selección de λ (igualdad numérica); selección de 20 semillas reproducible; un pliegue de prueba corto ejecuta sin error para cada método.
- Pruebas de no fuga (ya existen): ningún run de prueba en entrenamiento ni validación; λ no depende de datos de prueba.

## Criterios de aceptación
- `pytest tests/` pasa.
- `docs/resultados/comparacion_completa.json` existe con todos los K, métodos, semillas, folds, runs y pérdidas.
- Los JSON de `piloto_seleccion.json` y `piloto2_seleccion.json` no cambian (sha256 antes y después).
- Figuras generadas.
- No hay modificaciones en `Dataset/`.

## Riesgos
- Tiempo de cómputo: 4 folds × (20 aleatorio + 3 métodos) × 5 K + baseline. Si se estima más de 3 h, reportar la estimación antes de lanzar.
- λ en el límite inferior puede persistir con 1e-10; se registra sin ampliar más.
- Cuatro grupos del mismo corazón; resultados indicativos.

## Formato del resultado (Codex)
ESTADO: COMPLETADO / PARCIAL / BLOQUEADO
ARCHIVOS: [creados o modificados]
PRUEBAS: [aprobadas, fallidas, omitidas]
CAMBIOS: [resumen breve]
TIEMPOS: [selección y reconstrucción, duración total]
RIESGOS: [relevantes]
PENDIENTES: [no resueltos]
