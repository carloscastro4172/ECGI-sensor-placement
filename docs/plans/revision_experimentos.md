# Protocolo de la revisión del manuscrito (experimentos E1–E9)

Registrado antes de ejecutar E2 y E3. Los protocolos congelados originales (manifiesto, malla de λ, semillas 0–19, 42, 12345, 987 y `comparacion_protocolo.json`) no cambian. Los resultados nuevos van a `docs/resultados/revision/` y no sobrescriben ningún JSON previo.

## E1 — NSGA-II frente al arreglo completo (análisis, sin reentrenar)

- Datos: `docs/resultados/nsga2_historia/2obj_s{0..4}.json` (5 semillas × 4 pliegues), `docs/resultados/canales_limpios.json` (arreglo completo, 192 electrodos).
- Regla de elección de NSGA-II: entre individuos con K ≤ k, el de menor RE de entrenamiento; se reporta su RE de prueba. Igual que `tools/correr_nsga2.py`.
- Comprobación de canalización: la semilla 0 con K=32 debe reproducir `canales_limpios.json` (tolerancia 1e-4).
- Decisión: se afirma que NSGA-II con un presupuesto K "iguala o mejora" al arreglo completo solo si la media entre semillas es ≤ 0,452 **y** se reportan los pliegues en que pierde. No se usan p-valores.
- Script: `tools/revision_e1_nsga2_vs_completo.py`.

## E2 — Pérdida de sensores a varias tasas

- Selectores: aleatorio (semillas 0–19, media), Voronoi, D-óptimo, híbrido; K ∈ {16, 32, 64}.
- λ: el de cada selector sobre el conjunto intacto, elegido con los grupos de entrenamiento del pliegue (`elegir_lambda_grupos`), y fijo tras la pérdida.
- Tasas de pérdida: p ∈ {0,1; 0,2; 0,3; 0,4}. Pérdida aleatoria y pérdida informativa (`_perdida_informativa`, que solo depende de A).
- Semillas de pérdida aleatoria: 12345 (original) y 20001–20004 (nuevas, para no reutilizar la original como única réplica).
- Hipótesis H2e: con pérdida informativa, el híbrido K=32 tiene RE medio menor que el aleatorio K=32 a todas las tasas.
- Decisión: H2e se acepta si la media es menor a cada tasa y en ≥ 3 de 4 pliegues. En otro caso se reporta como no sostenida. No se elige la tasa después de ver resultados.
- Unidad: pliegue. Métrica: RE.
- Script: `tools/revision_e2_perdidas.py`.

## E3 — Calibración con la misma separación de runs y α corregido

- Partición: la misma que `docs/resultados/conformal_separacion.json` (impares selección, pares calibración), usando `dividir_runs`.
- Hiperparámetros (δ, ν²): se re-seleccionan con runs de selección (`seleccionar`), como en el JSON original. Se reporta si coinciden con (0,1; 1e-3).
- Factor de escala: el de `conformal_separacion.json` (0,933), sin reestimar, salvo que cambie (δ, ν²).
- **Corrección de α:** el intervalo score usa α = 1 − nivel nominal (0,50, 0,10, 0,05). El JSON original usa α = 0,20 para el 50 %, lo que no es el score estándar. Se reporta el IS corregido y el original.
- Prueba: I1, K=32, semilla 0 para los selectores; cuatro métodos.
- Métricas: cobertura, anchura, IS. Intervalo de confianza por **bootstrap sobre runs** de I1 (10 runs, 2000 remuestreos), no sobre frames.
- Decisión: un nivel se considera "calibrado" si la cobertura empírica del mejor método está en ±0,05 del nominal con IC95 que incluya el nominal. Si no, se reporta como no calibrado.
- Limitación conocida a reportar: el predictor de calibración usa dos grupos y la mitad de los runs; el de I1 usa tres grupos y todos los runs.
- Script: `tools/revision_e3_calibracion.py`.

## E4 — Sensibilidad a la matriz BEM independiente

- Bloqueado: bempp-cl no está instalado y no hay artefacto de la matriz independiente en el repositorio. Se intentará solo si la instalación es viable; si no, se marca como bloqueado.

## E5 — Tests unitarios

- `UTAH2002_DIR=Dataset/Utah-2002-05-15 pytest tests` con el entorno `/home/carlos/.venvs/ecgi`. Resultado real, sin reclasificar omitidos.

## E6 — Eje z

- Cálculo de la fracción de electrodos con z > mediana (coordenada del mesh, mm), para K=32, con `tools/utah2002_protocolo.seleccion` y `tank_192.pts`. Sin documentación de eje vertical en el dataset: se describe en coordenadas del mesh.

## E7 — Reconstrucción de un frame (figura F1)

- Run de Control, frame y regla fijados antes de generar la figura: frame de mediana de RE del baseline K=192 en Control. Solo cálculo.

## E8 — Revisión de fugas (lectura de código)

- Revisado: `tools/correr_nsga2.py` (selección por RE de entrenamiento), `tools/utah2002_protocolo.py` (λ con grupos de entrenamiento), `tools/correr_conformal_separacion.py` (calibración con runs de calibración; hiperparámetros con selección).

## E9 — Sensibilidad al ruido ν

- No ejecutado: en el estimador de Tikhonov el ruido solo entra en λ = ν²/τ², así que la rejilla de λ absorbe ν. El experimento no aporta información nueva. Se justifica en el texto.
