# Utah-2002 sobre runs crudos Implementation Plan

> **For agentic workers:** Implementar con Codex (`codex:codex-rescue`). Pasos con checkbox. No hacer commits ni push. No modificar `Dataset/`.

**Goal:** Sustituir el cargador de sesiones derivadas (`Mats/utah_N.mat`, que no existen en el dataset oficial) por un cargador de runs crudos. Rehacer sobre ellos la validación directa y el baseline Tikhonov, con particiones por intervención.

**Architecture:** `tools/utah2002_runs.py` lee cada run crudo (`Interventions/<Grupo>/<Torso|Cage>/rsm15may02-{ts|cage}-NNNN.mat`, campo `ts.potvals`, leads × frames) y empareja torso con cage por número de run. La validación directa y Tikhonov se reutilizan de `tools/utah2002_forward.py` y `tools/utah2002_tikhonov.py`. Los módulos antiguos basados en `utah_N` quedan sin uso y no se borran.

**Tech Stack:** Python 3, numpy, scipy, pytest. Sin dependencias nuevas.

**Spec:** Decisiones de la sesión: dataset de trabajo `Dataset/Utah-2002-05-15` (copia oficial EDGAR, datos idénticos a la de Dagoberto); reemplazar el cargador derivado por runs crudos.

## Global Constraints

- Ruta del dataset solo por variable de entorno `UTAH2002_DIR`. Nunca escrita en código ni en el plan.
- No modificar `Dataset/`, `Códigos_Dagoberto/` ni `Papers/`.
- Dimensiones verificadas en runs crudos: torso 192 canales, cage 599, ambos con el mismo número de frames por par.
- Grupos: `Control`, `I1`, `I2`, `I3`. Runs por grupo (de `configfile.json` y del header): Control torso 3–8, I1 9–18, I2 19–22, I3 27–35 (el mismo número en Cage).
- No usar `Mats/utah_N` ni `utah_data.mat`: son derivados.
- Sin preprocesado en la carga.
- Sin commits ni push.

## Review Focus

1. **Par torso-cage con distinto número de frames:** error explícito con los dos nombres de archivo.
2. **Run de la lista ausente en disco:** error explícito, sin saltarlo en silencio.
3. **NaN o inf:** se cuentan y se reportan por run; no se rellenan.
4. **Fuga entre particiones:** la selección de λ usa solo runs de validación; el error se reporta en runs de prueba que no se usaron para elegir λ.
5. **Runs de un mismo grupo en validación y prueba:** prohibido en la evaluación principal. La partición es por grupo.

---

### Task 1: Cargador de runs crudos

**Files:**
- Create: `tools/utah2002_runs.py`
- Test: `tests/test_utah2002_runs.py`

**Interfaces:**
- Consumes: ninguno (solo `scipy.io.loadmat`).
- Produces:
  - `listar_runs(root: str) -> dict[str, list[int]]` con las claves `Control`, `I1`, `I2`, `I3` y los números de run.
  - `load_run(root: str, grupo: str, run: int) -> dict` con `torso` (192×T), `cage` (599×T), `label`, `numframes` y `path_torso`, `path_cage`.

- [ ] **Step 1: Pruebas** (se omiten si `UTAH2002_DIR` no existe)
  - `listar_runs` devuelve 4 grupos y los números del plan.
  - `load_run(ROOT, 'Control', 3)`: `torso.shape[0] == 192`, `cage.shape[0] == 599`, `torso.shape[1] == cage.shape[1]`.
  - Par con distinto T lanza `ValueError` (prueba con archivos sintéticos en `tmp_path`).
- [ ] **Step 2: Confirmar fallo.**
- [ ] **Step 3: Implementar** con `loadmat(struct_as_record=False, squeeze_me=True)['ts'].potvals`.
- [ ] **Step 4: Pasar pruebas** con `UTAH2002_DIR=...`.

---

### Task 2: Validación directa por run

**Files:**
- Create: `tools/utah2002_runs_validacion.py`
- Test: `tests/test_utah2002_runs_validacion.py`

**Interfaces:**
- Consumes: `load_run` de Task 1; `load_bem(root)` de `tools/utah2002_io.py` (la BEM medida, 192×599).
- Produces: `validar_run(torso, cage, A) -> dict` con `corr_mediana`, `rel_err`, `rel_err_escalado`, `alpha` y `corr_control` (permutación de columnas de cage, semilla 42).

- [ ] **Step 1: Pruebas**: para un run de cada grupo, `corr_mediana > 0.9` y `corr_control < 0.3`. Estas cotas son provisionales: confirmar con los números reales y ajustarlas solo si el dato lo justifica, documentando por qué.
- [ ] **Step 2: Confirmar fallo.**
- [ ] **Step 3: Implementar** con canales de desviación cero excluidos de la correlación.
- [ ] **Step 4: Pasar pruebas** y generar tabla por run: grupo, run, `corr_mediana`, `rel_err`, `alpha`, `corr_control`.

---

### Task 3: Tikhonov con partición por grupo

**Files:**
- Create: `tools/utah2002_runs_tikhonov.py`
- Test: `tests/test_utah2002_runs_tikhonov.py`

**Interfaces:**
- Consumes: `load_run`, `load_bem`, `reconstruir`, `metricas` (de `tools/utah2002_tikhonov.py`).
- Produces: `evaluar_grupo_prueba(root: str, grupo_prueba: str, grupos_validacion: list[str], lambdas: list[float]) -> dict` con `lam` elegido, `rmse`, `cc` y `re` en los runs de prueba.

- [ ] **Step 1: Pruebas**: con datos sintéticos, λ se elige en validación y la métrica se calcula en prueba sin tocar esos runs.
- [ ] **Step 2: Confirmar fallo.**
- [ ] **Step 3: Implementar.** Malla fina de λ (`numpy.logspace(-6, 1, 36)`), elegida solo con runs de validación. Concatenar runs de un mismo grupo en el tiempo.
- [ ] **Step 4: Pasar pruebas.** Ejecutar la evaluación con cada grupo como prueba (leave-one-intervention-out) y reportar tabla de métricas y λ por fold.

---

## Verificación final

- [ ] `pytest tests/ -v` sin dataset: pasan las pruebas de error y de sintético.
- [ ] `UTAH2002_DIR=... pytest tests/ -v`: todas pasan.
- [ ] `git status`: solo `tools/`, `tests/` y `docs/plans/` nuevos. Ningún archivo bajo `Dataset/`.
- [ ] Informe: tabla de validación directa por run, tabla de Tikhonov leave-one-group-out, NaN por run y λ por fold.

## Formato de respuesta esperado

ESTADO, ARCHIVOS, PRUEBAS, CAMBIOS, RIESGOS, PENDIENTES (máximo 10 líneas).
