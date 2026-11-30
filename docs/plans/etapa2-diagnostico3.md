# Etapa 2, tercer diagnóstico: máscaras, baseline con δ ampliada y calentamiento de la red

> Para Codex. Decisiones aprobadas por el usuario. No cambiar la arquitectura de la red, los límites de ℓ, las particiones ni las métricas. No ejecutar 5 miembros ni 4 folds. No modificar `Dataset/`, `Papers/`, ni ningún JSON o log existente en `docs/resultados/` (incluidos `etapa2_piloto.json`, `etapa2_diagnostico.json`, `comparacion_completa.json`, `piloto_seleccion.json`, `piloto2_seleccion.json`). Escribir solo en archivos nuevos. No hacer commits. No implementar BEM.

**Entorno:** `/home/carlos/Documents/seismic-wave-modeling-thesis/.conda/envs/FEM/bin/python` (PyTorch 2.15.0 CPU). No instalar ni modificar nada. Dataset por `UTAH2002_DIR=/home/carlos/Documents/ECG_PROJ/Clase/Dataset/Utah-2002-05-15`.

**Estado previo:** la prioridad 1 ya se verificó (ver Parte 0). No hay defecto de implementación en el enmascarado. Hipótesis a registrar, no a corregir: la representación agregada es un vector de 64 valores por muestra.

## Parte 0. Verificación de máscaras (ya ejecutada; repetir como prueba unitaria)

Pruebas en `tests/test_etapa2_mascaras.py`:
1. Cambiar `y` en electrodos con m=0 no cambia μ ni ℓ (máx. diferencia = 0).
2. Cambiar posiciones de electrodos con m=0 no cambia μ (máx. diferencia = 0).
3. Permutación coherente de valores, máscara y posiciones no cambia μ (tolerancia 1e-6).
4. Subconjuntos distintos cambian la salida.
5. Cambiar K (32 → 64, conjunto contenido) cambia la salida.

Si alguna falla, detenerse, documentar en `docs/resultados/etapa2_diagnostico3.json` (campo `defecto_mascara`) y no entrenar.

## Parte 1. Baseline gaussiano: δ ampliada una vez

- Definición matemática: el prior es Σ_x + δI. Para que Σ_x + δI sea definida positiva y la posterior esté bien definida, δ > 0. Comprobar con Cholesky en el código; si falla, error explícito.
- Rejilla de δ: {0.001, 0.01, 0.1} (existente) ∪ {0.3, 1, 3}. Ampliación única. No añadir valores más allá de 3 sin nueva aprobación.
- Rejilla de σ²: {1e-4, 1e-3, 1e-2, 1e-1} (sin cambios).
- Selección: NLL media sobre las tres rotaciones de validación interna (Control, I2, I3 como validación; el resto como ajuste). Nada de I1.
- Registrar por (δ, σ²): NLL de validación, cobertura 50/90/95 %, anchura de intervalos al 90 %, RE, CC, RMSE (promedio sobre rotaciones y métodos).
- Evaluación en I1 con el par elegido, solo para reportar.
- Comparar explícitamente con el diagnóstico anterior (δ=0.1, σ²=1e-3).

## Parte 2. Red: calentamiento y prueba de sobreajuste

### 2a. Calentamiento de la media (MSE)
- Mismo subconjunto del diagnóstico anterior: 256 frames del ajuste de la rotación I2 (ajuste = Control, I3), semilla 0.
- Paso 1: entrenar solo μ con MSE sobre x̃, mismo lote (32), misma tasa 1e-3, hasta 3000 pasos.
- Paso 2 (prueba de sobreajuste): tras el MSE, evaluar con máscara completa (K=192) sobre los 256 frames.
- **Criterios diagnósticos (todos):** CC ≥ 0.95; RMSE normalizado ≤ 0.30; reducción del RMSE ≥ 50 % respecto al RMSE inicial.
- Si no los cumple: detenerse, registrar curva y diagnóstico en el JSON, no seguir.

### 2b. Continuación con NLL (solo si 2a se supera)
- Continuar desde los pesos de 2a con pérdida gaussiana, tasa de aprendizaje **menor**: 1e-4. Mismos límites de ℓ (no modificarlos).
- Entrenamiento por rotaciones de validación interna (Control, I2, I3). Hasta 50 épocas con paciencia 10 sobre la NLL de validación. Calentamiento MSE de 3000 pasos antes de cada rotación, con la misma configuración.
- Época final = mediana de las épocas elegidas. Reentrenar con el ajuste externo completo {Control, I2, I3} hasta esa época (calentamiento incluido). Evaluar en I1 una sola vez.

### 2c. Registro obligatorio, por separado
- RMSE, CC, NLL (por época, en validación).
- Varianzas: exp(ℓ) mínimo, mediano y máximo por época.
- Saturación: fracción de nodos con |ℓ| ≥ 3.9 (cerca del límite ±4) por época.
- Norma de gradiente máxima y mediana por época.
- Tiempo por época, tiempo total, memoria pico.
- Si la saturación persiste (> 10 % de nodos en el límite en la época final), presentar un diagnóstico. No modificar los límites de ℓ.

## Parte 3. Fuga y recursos

- I1 fuera de entrenamiento, normalización, calentamiento, selección de δ, σ² y parada. Verificar con assert.
- Memoria pico < 4 GiB. Tiempo por época y total registrados.

## Salida

- `docs/resultados/etapa2_diagnostico3.json` y `docs/resultados/etapa2_diagnostico3.log`.
- Figuras nuevas: `docs/resultados/figuras/etapa2_diagnostico3_curvas.png` (RMSE, CC y NLL por paso o época, para calentamiento y para NLL) y `docs/resultados/figuras/etapa2_diagnostico3_baseline.png` (cobertura al 90 % frente a δ y σ²).

## Criterios de aceptación

- Hashes de todos los JSON previos iguales antes y después.
- Pruebas de máscaras y pruebas de la etapa 2 pasan.
- Rejilla de δ ampliada una sola vez, con valores válidos.
- Diagnóstico de la red con criterios aplicados tal como están escritos.
- Parada en el punto que corresponda según los criterios.

## Formato del resultado (Codex)

ESTADO: COMPLETADO / PARCIAL / BLOQUEADO
ARCHIVOS: [creados]
PRUEBAS: [aprobadas, fallidas]
MASCARAS: [resultado de la Parte 0]
BASELINE: [δ, σ² elegidos; cobertura, anchura, RE, CC; comparación con el diagnóstico anterior]
RED: [criterios de 2a, épocas, RMSE, CC, NLL, varianzas, saturación]
RECURSOS: [memoria, tiempo]
FUGA: [comprobaciones]
PENDIENTES: [no resueltos]
