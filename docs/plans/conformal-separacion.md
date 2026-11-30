# Corrección de separación del piloto conformal y repetición (I1, K=32)

> Para Codex. Corrige el incumplimiento del requisito 4 del piloto conformal. No cambiar δ, σ², la rejilla, las métricas ni el resto del protocolo. No ejecutar folds ni K adicionales. No modificar `Dataset/`, `Papers/`, ni los JSON existentes en `docs/resultados/` (en particular `conformal_piloto.json`, que se conserva como resultado previo). Escribir archivos nuevos. No hacer commits. Usar `/home/carlos/Documents/seismic-wave-modeling-thesis/.conda/envs/FEM/bin/python`; no instalar nada.

**Problema:** las predicciones de calibración para los runs de un grupo g se hacen con un prior μ_x, Σ_x ajustado con los otros dos grupos completos, que incluyen sus runs de selección. Así los cuantiles dependen de runs de selección (`cuantiles_independientes_de_runs_seleccion: false`).

**Corrección:** para predecir los runs de calibración del grupo g, el prior se ajusta solo con los runs de **calibración** de los otros dos grupos. Para predecir I1 (evaluación final) el prior usa los tres grupos completos, como antes. Así ningún run de selección influye en los cuantiles.

## Pasos

1. Partición por runs (igual que el piloto anterior): en cada grupo, selección = índices impares y calibración = índices pares. Verificar disjunción y que las listas coinciden con `conformal_piloto.json` (campo `separacion`).
2. Selección de δ y σ²: re-seleccionar solo con runs de selección (rejilla vigente). Registrar si coincide con δ=0,1 y σ²=10⁻³; si no coincide, usar el par re-seleccionado y reportarlo.
3. Priors de calibración: para cada grupo g ∈ {Control, I2, I3}, ajustar μ_x, Σ_x con los runs de **calibración** de los otros dos grupos; predecir los runs de calibración de g. Assert: ningún run de selección aparece en el ajuste de esas predicciones.
4. Cuantiles conformales con corrección ⌈(n+1)(1−α)⌉/n sobre los residuos normalizados de calibración, niveles 0,50, 0,90 y 0,95. Registrar q, n y runs de calibración.
5. Factor de escala s: mantener el valor congelado de `conformal_piloto.json` (0,933) salvo que el paso 2 cambie δ/σ²; si cambia, reestimarlo con el mismo criterio (validación interna, sin I1) y reportarlo.
6. Evaluar I1 (K=32, 4 métodos, semilla 0) con prior de los tres grupos completos. Métricas: cobertura, anchura, IS, por run y agregadas, para gaussiano original, factor de escala y conformal.
7. Media: verificar que μ, RMSE, CC y RE no cambian entre gaussiano, escala y conformal (diferencia 0).

## Pruebas automatizadas (nuevas, en `tests/test_conformal_separacion.py`)

- Los cuantiles no cambian si se alteran los frames o runs de selección (modificar esos datos y comparar q con tolerancia 0).
- Las predicciones de calibración de g no dependen de los runs de selección de ningún grupo.
- Los cuantiles dependen de los runs de calibración (cambiar un run de calibración cambia q).
- I1 no entra en prior, selección, calibración ni cuantiles (assert + prueba de que alterar I1 no cambia q).
- Cuantil con corrección de muestra finita en un caso pequeño a mano.
- Mantener las pruebas existentes de conformal.

## Salida

- `docs/resultados/conformal_separacion.json` y `docs/resultados/conformal_separacion.log` (nuevos).
- Incluir comparación con el resultado previo (`conformal_piloto.json`): cuantiles antes y después, cobertura y anchura de I1 antes y después, con el campo `estado` = `completo` solo si `cuantiles_independientes_de_runs_seleccion` es verdadero.
- Hashes de los JSON previos antes y después.

## Formato del resultado (Codex)

ESTADO: COMPLETADO / PARCIAL / BLOQUEADO
ARCHIVOS: [creados]
PRUEBAS: [aprobadas, fallidas]
SEPARACION: [runs por grupo; δ, σ² re-seleccionados]
CUANTILES: [q antes y después por nivel]
I1: [cobertura, anchura, IS antes y después]
MEDIA: [identidad]
FUGA: [comprobaciones]
PENDIENTES: [no resueltos]
