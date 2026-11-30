# Etapa 2: diagnóstico de sobrecobertura del baseline y de subajuste de la red

> Para Codex. Decisiones aprobadas por el usuario. No cambiar arquitectura, tasa de aprendizaje, pérdida ni particiones. No ejecutar 5 miembros ni los 4 folds. No modificar `Dataset/`, `Papers/`, ni ningún JSON existente en `docs/resultados/` (ni `piloto_seleccion.json`, `piloto2_seleccion.json`, `comparacion_completa.json`, `comparacion_protocolo.json`, `etapa2_piloto.json`, `etapa2_piloto.log`). No hacer commits. No implementar BEM.

**Goal:** diagnosticar (1) la sobrecobertura del baseline gaussiano variando σ², (2) el subajuste de la red mediante prueba de sobreajuste y, si la supera, entrenamiento con paciencia 10 y hasta 50 épocas. Prueba externa: I1, K=32, semilla 0. Mantener I1 fuera de normalización, entrenamiento, selección y parada temprana.

**Reutilizar:** `tools/etapa2_probabilistico.py` (modelo, pérdida, posterior, métricas), `tools/correr_etapa2_piloto.py` (funciones `transformar`, `entrenamiento`, `parametros_prior`, `sistema_normalizado`, `evaluar_modelo`, `comprobar_limites`), `tools/utah2002_particiones.py`, `tools/utah2002_protocolo.py`. No duplicar.

**Entorno:** usar `/home/carlos/Documents/seismic-wave-modeling-thesis/.conda/envs/FEM/bin/python` (PyTorch 2.15.0 CPU disponible). No instalar nada. No modificar ese entorno.

## Validación: solo grupos de entrenamiento externo

- Externo para I1: entrenamiento = {Control, I2, I3}.
- Selección de hiperparámetros por **rotación interna**: para cada g ∈ {Control, I2, I3}, validación = g, ajuste = los otros dos. Hiperparámetros elegidos por la media sobre las tres rotaciones.
- Normalización (medias y desviaciones de y y x): ajustada en el conjunto de ajuste de cada rotación, y en el entrenamiento externo para el modelo final. Nunca con validación ni con I1.
- I1 no se carga en ningún paso de entrenamiento ni de selección. Solo se evalúa al final, una vez fijadas las decisiones. Verificar con un assert que I1 no aparece en los conjuntos usados antes de la evaluación.

## Parte 1: baseline gaussiano, diagnóstico de σ²

1. **Escala de los datos.** Antes de elegir la rejilla, registrar la escala de y normalizado (varianza ≈ 1 por canal por construcción) y la varianza residual de un ajuste de referencia en el conjunto de ajuste (por ejemplo, residuo de `posterior_gaussiano` con σ² = 1e-2). Justificar en el JSON qué σ² corresponde a esa escala.
2. **Rejilla:** σ² ∈ {1e-4, 1e-3, 1e-2, 1e-1}. Mantener δ ∈ {0.001, 0.01, 0.1} y el resto del baseline como en el piloto 1.
3. **Selección:** para cada (δ, σ²), NLL gaussiano medio sobre cada rotación de validación; promedio sobre las tres rotaciones. Elegir el par de menor NLL promedio. Solo NLL de validación interna.
4. **Métricas por (δ, σ²) en validación:** NLL, cobertura 50/90/95 %, anchura media de intervalos, RE, CC, RMSE.
5. **Evaluación en I1** con el par elegido, solo para reportar: métricas por run y agregadas, y comparación con el piloto 1 (σ² = 0.01).
6. Si el mejor σ² queda en el borde de la rejilla, registrarlo como hallazgo, no ampliar la rejilla.

## Parte 2: red neuronal

### 2a. Prueba de sobreajuste (obligatoria antes de entrenar)

- Subconjunto de entrenamiento: 256 frames tomados del conjunto de ajuste de la rotación g = I2 (fijo, semilla 0).
- Entrenar sin parada temprana, con la misma arquitectura, tasa de aprendizaje y pérdida, durante hasta 300 pasos de mini-lote (lote 32) sobre ese subconjunto. Máscaras aleatorias como en entrenamiento.
- **Criterio de superación (todos):**
  - la pérdida media al final es menor que el 50 % de la pérdida inicial;
  - RMSE normalizado sobre los 256 frames < 0.2;
  - correlación espacial mediana sobre esos frames > 0.9;
  - ninguna pérdida ni gradiente no finitos.
- Registrar curva de pérdida, normas de gradiente (máximo y mediana por paso), y rango de exp(ℓ).
- Si **no** supera el criterio: **detenerse**, escribir el diagnóstico en `docs/resultados/etapa2_diagnostico.json` (campo `sobreajuste.superada: false`) y no entrenar más. No cambiar la arquitectura ni la tasa sin aprobación.

### 2b. Entrenamiento (solo si supera 2a)

- Hasta 50 épocas, paciencia 10 sobre la pérdida de validación.
- Una ejecución por rotación de validación interna (Control, I2, I3 como validación). Hiperparámetros fijos (no hay búsqueda): tasa 0.001, lote 32, clip de gradiente 5, ℓ = 4·tanh(ℓ_raw/4).
- Época elegida por rotación = mejor época de validación. Época final para el modelo externo = mediana de las tres épocas elegidas.
- Reentrenar con el entrenamiento externo completo {Control, I2, I3} hasta la época final, sin parada temprana. Evaluar en I1 una sola vez.
- Registrar por época: pérdida de entrenamiento y validación, tiempo de la época, memoria pico, norma de gradiente máxima y mediana, mínimo y máximo de exp(ℓ), fracción de ℓ en el límite de ±4 (saturación).

### 2c. Estabilidad de varianzas

- Reportar la fracción de nodos con ℓ saturado al límite.
- Reportar exp(ℓ) mínimo y máximo por época en validación.
- Si ℓ satura de forma sistemática, registrarlo como problema de estabilidad.

## Parte 3: métricas y comparación

Sobre I1, para el baseline (con σ² elegido) y la red, por método de selección (aleatorio semilla 0, voronoi, dopt, hibrido) con K=32:

- RE, CC, RMSE;
- NLL medio por nodo;
- cobertura al 50, 90 y 95 %;
- anchura media de intervalos al 90 %;
- PIT (histograma y KS).

Tabla comparativa del primer piloto (`etapa2_piloto.json`) y del segundo (`etapa2_diagnostico.json`), sin sobrescribir el primero.

## Recursos

- Memoria pico < 4 GiB (usar `comprobar_limites`).
- Tiempo por época y total registrados.
- Sin paralelismo de entrenamiento.

## Pruebas automatizadas

- Tests existentes de etapa 1 y etapa 2 siguen pasando con el entorno FEM.
- Nuevas: la rotación de validación no incluye I1; el diagnóstico de σ² elige solo con NLL de validación; la prueba de sobreajuste detecta un modelo que no aprende (caso con gradiente nulo debe fallar el criterio).

## Salida

- `docs/resultados/etapa2_diagnostico.json` y `docs/resultados/etapa2_diagnostico.log`.
- Figuras: `docs/resultados/figuras/etapa2_curvas_aprendizaje.png` (pérdida train/val por época, por rotación) y `docs/resultados/figuras/etapa2_sigma2_nll.png` (NLL de validación frente a σ²).
- No ejecutar 5 miembros ni 4 folds.

## Criterios de aceptación

- Hashes de los JSON anteriores iguales antes y después.
- Prueba de sobreajuste registrada (superada o no).
- Diagnóstico del baseline con σ² elegido solo por validación.
- Evidencia de ausencia de fuga (I1 fuera de normalización, entrenamiento, selección y parada).
- Pruebas automatizadas pasan.

## Formato del resultado (Codex)

ESTADO: COMPLETADO / PARCIAL / BLOQUEADO
ARCHIVOS: [creados o modificados]
PRUEBAS: [aprobadas, fallidas, omitidas]
SOBREAJUSTE: [superada o no; criterios]
BASELINE: [σ² elegido, cobertura, anchura]
RED: [épocas, curvas, métricas]
RECURSOS: [memoria, tiempo]
FUGA: [comprobaciones]
PENDIENTES: [no resueltos]
