# Etapa 2: piloto de calibración conformal para el baseline gaussiano (I1, K=32)

> Para Codex. Decisiones aprobadas por el usuario. La red neuronal queda cerrada temporalmente: no entrenar MLP ni Deep Ensembles. No ejecutar los cuatro folds ni todos los K. No modificar `Dataset/`, `Papers/`, ni ningún archivo existente en `docs/resultados/` ni los scripts previos en `tools/`. Escribir solo archivos nuevos. No hacer commits. No implementar BEM.

**Entorno:** `/home/carlos/Documents/seismic-wave-modeling-thesis/.conda/envs/FEM/bin/python`. No instalar nada.
**Datos:** `UTAH2002_DIR=/home/carlos/Documents/ECG_PROJ/Clase/Dataset/Utah-2002-05-15`. Externo de prueba: I1 (K=32, semilla 0). Entrenamiento externo: {Control, I2, I3}. I1 no entra en ningún paso excepto la evaluación final.

## 1. Modelo base congelado

- Baseline gaussiano con δ = 0.1 y σ² = 1e-3 (valores ya seleccionados). Media posterior μ congelada.
- Para predecir I1 se usa el prior ajustado con los tres grupos externos (μ_x, Σ_x de {Control, I2, I3}), igual que en el diagnóstico anterior.

## 2. Separación explícita de datos (por runs)

Dentro de cada grupo de {Control, I2, I3}, dividir los **runs** en dos conjuntos disjuntos y deterministas (semilla fija; alternar por índice de run en orden ascendente):

- **Selección** (S): runs de índice impar dentro de cada grupo. Se usan **solo** para re-seleccionar δ y σ² (rejilla anterior, criterio NLL). Si la selección coincide con δ=0.1, σ²=1e-3, se congela ese par.
- **Calibración** (C): runs de índice par dentro de cada grupo. Se usan **solo** para estimar los cuantiles conformales.

Para cada grupo g ∈ {Control, I2, I3} y para la selección/calibración:
- El modelo de predicción para los frames del grupo g se ajusta con los **otros dos grupos** (prior μ_x, Σ_x de esos dos grupos completos). Es decir, las predicciones de calibración son fuera de muestra respecto al grupo de origen.
- Verificar con assert que ningún run de calibración influye en el prior que predice esos mismos runs.

Los resultados de calibración no se usan para elegir δ ni σ². Los de selección no se usan para cuantiles.

## 3. Intervalos conformales

- Score normalizado por nodo y frame: `r = |x − μ| / σ` (σ = desviación posterior por nodo).
- Cuantil conformal por nivel de cobertura nominal 1 − α ∈ {0.50, 0.90, 0.95}: q = cuantil de orden ⌈(n+1)(1−α)⌉/n de los scores de calibración, con n = número de scores en calibración. Un único q por nivel, global sobre nodos y frames de calibración.
- Intervalo: μ ± q·σ.
- Registrar, por nivel: q, n, y el número de runs de calibración.

## 4. Advertencia obligatoria en el JSON y en el informe

- Los frames de un run están correlacionados en el tiempo. Los scores no son intercambiables entre frames. La garantía conformal marginal **no se aplica** de forma estricta a los frames de I1. Usar los cuantiles como calibración empírica, no como garantía estadística.
- Los cambios de distribución entre grupos (Control vs intervenciones, distintos protocolos de estimulación) rompen la intercambiabilidad. Registrarlo en el JSON.
- El modelo final para I1 usa tres grupos y los scores de calibración vienen de modelos con dos grupos. Es un desajuste conservador: documentarlo.

## 5. Métricas y comparación

Para I1, por método (aleatorio semilla 0, voronoi, dopt, hibrido) con K=32, y por run:

- Cobertura empírica al 50, 90 y 95 % para: (a) gaussiano original (z de la normal), (b) factor de escala s anterior (valor del diagnóstico 4, no recalcular), (c) conformal.
- Anchura media de intervalos al 90 %.
- Intervalo score por nivel: IS_α = (u − l) + (2/α)(l − x)·1{x < l} + (2/α)(x − u)·1{x > u}, con α = 0.10, 0.20 y 0.05 para los niveles 90, 50 y 95 % respectivamente.
- NLL gaussiana de referencia (solo para comparar; no es la métrica de la calibración conformal).

## 6. Comprobaciones obligatorias

1. **Media sin cambios:** μ antes y después de calibrar es idéntica (diferencia máxima = 0). RMSE, CC y RE de la media se reportan idénticos antes y después.
2. **I1 fuera:** assert de que I1 no aparece en prior, selección de δ/σ², cuantiles ni en ninguna elección. El resultado de la calibración no cambia si se alteran los frames de I1 (prueba).
3. **Separación S/C:** assert de disjunción de runs entre S y C dentro de cada grupo, y de que el cuantil no depende de runs de S.
4. **Pruebas unitarias nuevas** (`tests/test_conformal.py`):
   - Cuantil con corrección de muestra finita correcto en un caso pequeño a mano.
   - Cobertura empírica en datos gaussianos sintéticos iid cercana al nominal (tolerancia acotada, semilla fija).
   - Intervalo score correcto en casos a mano (dentro, por debajo, por encima).
   - La media posterior no cambia al aplicar la calibración.
   - Calibración no depende de datos de I1 (alterar I1 no cambia q).
5. Mantener las pruebas existentes.

## 7. Registro por run, grupo y nivel

En el JSON: lista de runs de I1 con cobertura, anchura e IS por nivel y por método; agregados por método y nivel; cuantiles q y n por nivel; lista de runs de calibración y selección por grupo; hashes de los JSON previos.

## 8. Salida

- `docs/resultados/conformal_piloto.json` y `docs/resultados/conformal_piloto.log`.
- Figura: `docs/resultados/figuras/conformal_cobertura.png` (cobertura empírica frente a nominal, por método y método de calibración) y `docs/resultados/figuras/conformal_anchura.png` (anchura al 90 % por método).

## 9. Recursos

Sin entrenamiento de red: el cálculo es lineal y rápido. Memoria pico < 4 GiB. Tiempo total registrado.

## Criterios de aceptación

- Hashes de resultados anteriores iguales antes y después.
- Media, RMSE, CC y RE idénticos antes y después de calibrar.
- Separación S/C y de I1 verificada con assert y pruebas.
- Pruebas automatizadas pasan.
- Advertencias de dependencia temporal y de cambio de distribución registradas.
- Detenerse después del piloto.

## Formato del resultado (Codex)

ESTADO: COMPLETADO / PARCIAL / BLOQUEADO
ARCHIVOS: [creados]
PRUEBAS: [aprobadas, fallidas]
SEPARACION: [runs de S y C por grupo; δ, σ² re-seleccionados o congelados]
RESULTADOS: [cobertura 50/90/95, anchura, IS por método; comparación con gaussiano y factor de escala]
MEDIA: [identidad antes y después]
RECURSOS: [memoria, tiempo]
LIMITACIONES: [dependencia temporal, cambio de distribución, desajuste de modelos]
PENDIENTES: [no resueltos]
