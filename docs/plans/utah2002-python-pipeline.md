# Pipeline Python sobre Utah-2002 Implementation Plan

> **For agentic workers:** Implementar con Codex (`codex:codex-rescue`). Pasos con checkbox. No hacer commits ni push. No modificar `Códigos_Dagoberto/` ni los `.mat` originales.

**Goal:** Cargar Utah-2002 desde los `.mat` de Dagoberto en Python, validar el modelo directo `torso ≈ A·epicardio` con la BEM medida, y calcular una reconstrucción Tikhonov de referencia con métricas.

**Architecture:** Un lector de sesiones y geometría (`tools/utah2002_io.py`) que reutiliza `tools/scirun_mat.py`, un módulo de validación directa y un baseline Tikhonov. Sin preprocesado en la carga. El procesado de Dagoberto (relleno de NaN, detrend, Savitzky–Golay) se reimplementa solo si está documentado en `utah.m`, y se aplica en un paso separado.

**Tech Stack:** Python 3, numpy, scipy, pytest. Sin dependencias nuevas.

**Spec:** Decisiones aprobadas por el usuario en la sesión actual: primero Utah-2002 como dataset de desarrollo, después Utah-10-03-02 con validación por sesión.

## Global Constraints

- Ruta del dataset por variable de entorno `UTAH2002_DIR`, nunca escrita en código ni en el plan.
- No modificar `Códigos_Dagoberto/`, `Dataset/` ni `Papers/`.
- Dimensiones de referencia (verificadas): torso 192 canales, epicardio (cage) 599 nodos, `BEM_forward_transformation_measured_surface.mat` 192×599, `Mats/utah_{1..4}.mat` con `dataStruct.ecgRAW` (T×192) y `egmRAW` (T×599).
- Las matrices de Utah-2002 no se mezclan con Utah-10-03-02.
- No usar picos R hardcodeados de `utah.m`.
- Sin commits ni push.

## Review Focus

1. **Sesión sin campo `ecgRAW` o `egmRAW`:** `KeyError` con el nombre del campo.
2. **Dimensiones de torso o cage distintas de 192 o 599:** error explícito, no recorte silencioso.
3. **Valores NaN o inf en las señales:** se cuentan y se reportan; no se rellenan en la carga.
4. **Vector de Tikhonov con λ fuera de rango:** error si λ ≤ 0.
5. **Reconstrucción sobre la misma muestra usada para elegir λ:** la selección de λ usa solo una partición de validación.

---

### Task 1: Lector de Utah-2002

**Files:**
- Create: `tools/utah2002_io.py`
- Test: `tests/test_utah2002_io.py`

**Interfaces:**
- Consumes: `read_dense_double` de `tools/scirun_mat.py`.
- Produces:
  - `load_sesion(root: str, nombre: str) -> dict` con `ecg` (T×192), `egm` (T×599), `tags` y `path`. `nombre` ∈ {`utah_1`, `utah_2`, `utah_3`, `utah_4`}.
  - `load_bem(root: str) -> numpy.ndarray` de forma (192, 599).
  - `load_geometria(root: str) -> dict` con `cage` y `tank_192`, y las claves que contenga el `.mat` (`node`/`pts`, `face`/`fac`).

- [ ] **Step 1: Pruebas**

```python
def test_bem_forma(): assert load_bem(ROOT).shape == (192, 599)
def test_sesion_forma():
    s = load_sesion(ROOT, "utah_1")
    assert s["ecg"].shape[1] == 192 and s["egm"].shape[1] == 599
    assert s["ecg"].shape[0] == s["egm"].shape[0]
def test_campo_ausente_key_error(tmp_path): ...  # savemat con dataStruct sin ecgRAW
```
Las pruebas con dataset se omiten si `UTAH2002_DIR` no existe.

- [ ] **Step 2: Confirmar fallo**, `pytest tests/test_utah2002_io.py -v`.
- [ ] **Step 3: Implementar.** `scipy.io.loadmat(struct_as_record=False, squeeze_me=True)` para las sesiones; el lector SCIRun para la BEM. Transponer a T×C al cargar.
- [ ] **Step 4: Pasar pruebas**, con `UTAH2002_DIR=... pytest`.

---

### Task 2: Validación del modelo directo

**Files:**
- Create: `tools/utah2002_forward.py`
- Test: `tests/test_utah2002_forward.py`

**Interfaces:**
- Consumes: `load_sesion`, `load_bem` de Task 1.
- Produces: `validar_directo(ecg, egm, A) -> dict` con `rel_err`, `rel_err_escalado`, `alpha`, `corr_mediana` (correlación espacial por instante, ignorando canales constantes) y `corr_control` (mediana con permutación de columnas de epicardio, semilla 42).

- [ ] **Step 1: Pruebas**: para cada sesión, `corr_mediana > 0.98` y `corr_control < 0.3`. Valores de referencia de la sesión anterior: 0,995 y 0,994 de correlación; control entre −0,18 y 0,14.
- [ ] **Step 2: Confirmar fallo.**
- [ ] **Step 3: Implementar** con `ecg.T` y `egm.T` (192×T y 599×T), `A @ egm.T`, y la métrica descrita. Mismas fórmulas que el script de control previo.
- [ ] **Step 4: Pasar pruebas.**

---

### Task 3: Baseline Tikhonov con selección de λ por validación

**Files:**
- Create: `tools/utah2002_tikhonov.py`
- Test: `tests/test_utah2002_tikhonov.py`

**Interfaces:**
- Consumes: `load_sesion`, `load_bem` de Task 1.
- Produces:
  - `reconstruir(A: ndarray, y: ndarray, lam: float) -> ndarray`: resuelve `min ‖A x − y‖² + λ‖x‖²` en forma de sistema normal o SVD. `y` es 192×T y la salida 599×T.
  - `elegir_lambda(A, y_train, y_val, x_val, candidatos) -> float`: λ que minimiza el error de reconstrucción en validación.
  - `metricas(x_hat, x_true) -> dict` con `rmse`, `cc` (correlación espacial mediana por instante) y `re` (error relativo).

- [ ] **Step 1: Pruebas.** Con A y x sintéticos (A aleatorio 192×599 con semilla fija, x conocido, y = A x sin ruido), `reconstruir` con λ muy pequeño recupera x con `re < 0.05`. `elegir_lambda` devuelve un elemento de `candidatos`.
- [ ] **Step 2: Confirmar fallo.**
- [ ] **Step 3: Implementar** con SVD de A: `x = V diag(s/(s²+λ)) Uᵀ y`.
- [ ] **Step 4: Pasar pruebas.** Con dataset: partir la sesión en mitades temporales, elegir λ en la primera y reportar métricas en la segunda. Nunca elegir λ con los datos de prueba.

---

## Verificación final

- [ ] `pytest tests/ -v` sin dataset: pasan las pruebas de error.
- [ ] `UTAH2002_DIR=... pytest tests/ -v`: todas pasan, incluida la validación directa con `corr_mediana > 0.98`.
- [ ] `git status`: solo `tools/`, `tests/` y `docs/plans/` nuevos.
- [ ] Informe de Codex con: métricas de validación directa por sesión, λ elegido por sesión, métricas Tikhonov en prueba, y NaN por sesión.

## Formato de respuesta esperado

ESTADO, ARCHIVOS, PRUEBAS, CAMBIOS, RIESGOS, PENDIENTES (máximo 10 líneas).
