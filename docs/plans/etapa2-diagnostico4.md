# Etapa 2, cuarto diagnóstico: media por MSE congelada y varianza por NLL; calibración del baseline

> Para Codex. Decisiones aprobadas por el usuario. Mantener la arquitectura (64 dimensiones, decodificador 65→256→256→1198). No cambiar límites de ℓ (±4 mediante 4·tanh(ℓ/4)). No implementar β-NLL. No ampliar el espacio latente. No ejecutar 5 miembros ni 4 folds. No modificar `Dataset/`, `Papers/`, ni ningún archivo existente en `docs/resultados/` ni en `tools/` previo. Escribir solo archivos nuevos. No hacer commits. No implementar BEM.

**Entorno:** `/home/carlos/Documents/seismic-wave-modeling-thesis/.conda/envs/FEM/bin/python` (PyTorch 2.15.0 CPU). No instalar ni modificar nada.

**Datos:** `UTAH2002_DIR=/home/carlos/Documents/ECG_PROJ/Clase/Dataset/Utah-2002-05-15`. Externo: I1 (prueba, K=32, semilla 0), entrenamiento externo {Control, I2, I3}. Validación interna: rotaciones (Control, I2, I3 como validación; el resto como ajuste). I1 no entra en normalización, entrenamiento, selección ni calibración.

## Parte A. Media por MSE (selección por validación interna)

1. Entrenar μ con MSE sobre x̃ (normalización del ajuste de cada rotación). Lote 32, tasa 1e-3, hasta 3000 pasos. Evaluar en validación interna cada 250 pasos (RMSE y CC sobre frames de validación con máscara completa K=192 y con máscaras de K=32 de semilla fija 987).
2. Selección del número de pasos: para cada rotación, el paso con menor RMSE de validación. Número de pasos final = mediana de las tres rotaciones.
3. Reentrenar con el externo completo {Control, I2, I3} hasta ese número de pasos. Este es el modelo de media **fijo**.
4. Registrar curvas separadas de RMSE y CC (entrenamiento y validación interna).

## Parte B. Varianza por NLL con media congelada

1. Partir del modelo de la Parte A. Congelar **todos** los parámetros excepto los de la rama de log-varianza: los pesos y sesgos que producen ℓ_raw (filas 599–1197 de la última capa del decodificador). Los parámetros de μ (filas 0–598 de la última capa, y todas las capas anteriores) quedan congelados (`requires_grad=False`).
2. Pérdida: NLL gaussiana con μ detachado. Verificar en código que `mu.detach()` se usa en la pérdida y que el gradiente solo llega a la rama de varianza.
3. Tasa 1e-4 (Adam). Hasta 50 épocas, paciencia 10 sobre la NLL de validación interna, por rotación. Época final = mediana de las épocas elegidas. Reentrenar la rama de varianza con el externo completo hasta esa época.
4. Límites de ℓ: 4·tanh(ℓ_raw/4), sin cambios.
5. **Verificación automática obligatoria:** guardar un hash SHA-256 de los parámetros congelados (todos los de μ y de las capas compartidas) antes de la Parte B y después de cada época. Deben ser idénticos. Además, la predicción media μ sobre los frames de validación y de I1 debe coincidir bit a bit antes y después de entrenar la varianza (diferencia máxima = 0). Si falla, detenerse y documentarlo.
6. Registrar por época, separado: NLL de entrenamiento y de validación interna; exp(ℓ) mínimo, mediano y máximo; saturación (fracción de nodos con |ℓ_raw| en el límite, es decir, |ℓ| ≥ 3.9); norma de gradiente (solo rama de varianza).

## Parte C. Baseline gaussiano con calibración posterior

1. Mantener δ=0.1 y σ²=1e-3 (ya seleccionados; no volver a seleccionar).
2. Calibración: factor s > 0 que multiplica la desviación estándar predicha: σ_cal = s·σ. Estimar s **solo** con predicciones fuera de muestra de las rotaciones de validación interna (Control, I2, I3). Para cada rotación, el baseline se ajusta con los otros dos grupos y predice el grupo de validación; juntar todos los residuos y elegir s en una rejilla logspace(−1, 1, 201) minimizando la NLL gaussiana media (o la que haga cumplir cobertura 90 %; elegir una sola y registrar cuál).
3. Congelar s antes de tocar I1. Guardar s en el JSON con su hash y el conjunto de datos usado.
4. Evaluar en I1: cobertura al 50/90/95 %, NLL, anchura media al 90 %, RMSE, CC, RE. Comparar **antes y después** de la calibración (s=1 frente a s congelado).

## Parte D. Comprobaciones de fuga y registro

- Assert: I1 no aparece en normalización, entrenamiento, selección de pasos, calibración ni parada.
- Métricas de entrenamiento, validación interna y prueba externa en secciones separadas del JSON.
- Pruebas automatizadas nuevas:
  1. Parámetros de μ congelados no cambian durante la Parte B (hash igual).
  2. μ idéntica antes y después de la Parte B (diferencia 0).
  3. Calibración: s no depende de I1 (el resultado no cambia si se alteran los frames de I1).
  4. Con s = 1, la calibración no altera las métricas.
- Mantener las pruebas existentes de máscaras y de etapa 2.

## Recursos

- Memoria pico < 4 GiB. Tiempo por época y total registrados.

## Salida

- `docs/resultados/etapa2_diagnostico4.json` y `docs/resultados/etapa2_diagnostico4.log`.
- Figuras nuevas: `docs/resultados/figuras/etapa2_diagnostico4_curvas.png` (RMSE, CC de la fase A; NLL, exp(ℓ) y saturación de la fase B, por época) y `docs/resultados/figuras/etapa2_diagnostico4_calibracion.png` (cobertura al 50/90/95 % antes y después de calibrar).

## Criterios de aceptación

- Hashes de todos los resultados previos iguales antes y después.
- Verificación de congelación: hash de parámetros de μ igual y μ idéntica.
- Factor s elegido solo con validación interna y congelado antes de I1.
- Pruebas automatizadas pasan.
- Detenerse después de presentar resultados; no ampliar el experimento.

## Formato del resultado (Codex)

ESTADO: COMPLETADO / PARCIAL / BLOQUEADO
ARCHIVOS: [creados]
PRUEBAS: [aprobadas, fallidas]
MEDIA: [pasos elegidos; RMSE y CC de validación y de I1]
VARIANZA: [época final; NLL; saturación; verificación de congelación]
BASELINE: [s congelado; cobertura, NLL, anchura antes y después]
RECURSOS: [memoria, tiempo]
FUGA: [comprobaciones]
PENDIENTES: [no resueltos]
