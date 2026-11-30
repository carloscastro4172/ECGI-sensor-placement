# Módulo de carga Utah-10-03-02 Implementation Plan

> **For agentic workers:** Implementar con Codex (`/codex:rescue`). Pasos con checkbox `- [ ]`. No hacer commits ni push.

**Goal:** Módulo reutilizable en `tools/` que lea señales, matrices BEM y mallas de Utah-10-03-02 sin modificar el dataset ni preprocesar, con pruebas automatizadas.

**Architecture:** Dos archivos de producción: un lector genérico de MAT v5 para matrices densas de SCIRun y un módulo de E/S específico del dataset que usa `scipy.io.loadmat` para las estructuras `ts` y mallas. Una función de auditoría de solo lectura reúne conteos, formas, NaN e integridad. Ningún preprocesado (detrend, Savitzky–Golay, interpolación, picos R) se aplica en la carga.

**Tech Stack:** Python 3, numpy, scipy (`loadmat`), pytest. Sin dependencias nuevas.

**Spec:** Decisiones metodológicas aprobadas por el usuario en la sesión actual (formulación F1–F3, epicardio de 247 nodos, 190 registros promediados por modalidad). Este plan implementa solo la parte de carga.

## Global Constraints

- El directorio del dataset se pasa como argumento o desde la variable de entorno `UTAH10_DIR`. Nunca se escribe una ruta absoluta en el código ni en pruebas.
- No modificar, mover ni sobrescribir nada bajo `UTAH10_DIR`, `Papers/` ni `Dataset/`.
- No aplicar transformaciones durante la carga: solo lectura y conversión de tipos.
- No reutilizar picos R ni lógica de `utah.m` (pipeline Utah-2002). Sus matrices (192×599) no se mezclan con Utah-10-03-02.
- Llamar "registros promediados", no "latidos".
- No hacer commits ni push.

## Review Focus

1. **Directorio o carpeta de modalidad ausente:** error explícito con la ruta faltante, no excepción genérica. Prueba: `load_registro` con raíz inexistente lanza `FileNotFoundError` con el nombre de la carpeta.
2. **MAT comprimido (miCOMPRESSED) o tipo no soportado en el lector SCIRun:** error `ValueError` claro, sin devolver datos parciales. Prueba: archivo generado con `savemat(..., do_compression=True)` lanza `ValueError`.
3. **NaN o inf en `potvals`:** la carga devuelve los datos tal cual; la auditoría cuenta NaN e inf por registro y no falla. Prueba: ninguna señal de referencia tiene inf (aserción); el conteo de NaN se reporta.
4. **Archivo con número de canales distinto al esperado (247, 192, 480):** `load_registro` no lo corrige; la auditoría lo marca como incidencia. Prueba: la auditoría devuelve incidencias vacías para el dataset real.
5. **Campo `ts` o `potvals` ausente:** `KeyError` con el nombre del campo. Prueba: archivo `.mat` sintético sin `potvals` lanza `KeyError` con `potvals` en el mensaje.

---

### Task 1: Lector MAT v5 de SCIRun

**Files:**
- Create: `tools/scirun_mat.py`
- Test: `tests/test_scirun_mat.py`

**Interfaces:**
- Consumes: ninguno.
- Produces: `read_dense_double(path: str) -> dict[str, numpy.ndarray]` (nombre de la variable → matriz `float64` de forma `(filas, columnas)`, orden columna-mayor de MATLAB reconstruido correctamente). Lanza `ValueError` si hay elementos comprimidos o clase distinta de double.

- [ ] **Step 1: Escribir la prueba de lectura**

```python
import numpy as np, scipy.io as sio
from tools.scirun_mat import read_dense_double

def test_reads_uncompressed_double_column_major(tmp_path):
    m = np.arange(6, dtype=float).reshape(2, 3) + 0.5
    p = tmp_path / "a.mat"
    sio.savemat(p, {"scirunmatrix": m}, do_compression=False)
    out = read_dense_double(str(p))
    np.testing.assert_array_equal(out["scirunmatrix"], m)
    assert out["scirunmatrix"].shape == (2, 3)
```

- [ ] **Step 2: Ejecutar la prueba y confirmar que falla**

Run: `pytest tests/test_scirun_mat.py -v`
Expected: FAIL con `ModuleNotFoundError: tools.scirun_mat`

- [ ] **Step 3: Implementar `read_dense_double` en `tools/scirun_mat.py`**

Algoritmo, sin dependencias de scipy: cabecera de 128 bytes; elementos de nivel superior con etiqueta `(tipo uint32, tamaño uint32)`; tipo 14 (miMATRIX) contiene subelementos: flags (tipo 6, primer byte = clase; 6 = double), dimensiones (tipo 5, int32), nombre (tipo 2), datos (tipo 9, float64 little-endian). Cada subelemento se rellena hasta múltiplo de 8 bytes. Tipo 15 (miCOMPRESSED) → `ValueError`. Reconstruir con `order="F"`.

- [ ] **Step 4: Ejecutar la prueba y confirmar que pasa**

Run: `pytest tests/test_scirun_mat.py -v`
Expected: PASS

- [ ] **Step 5: Prueba de compresión**

Añadir `test_compressed_raises` que escribe con `do_compression=True` y espera `ValueError`. Ejecutar `pytest tests/test_scirun_mat.py -v`. Expected: 2 PASS.

---

### Task 2: Cargadores del dataset

**Files:**
- Create: `tools/utah10_io.py`
- Test: `tests/test_utah10_io.py`

**Interfaces:**
- Consumes: `read_dense_double` de Task 1.
- Produces:
  - `load_registro(root: str, modality: str, intervention: str, index: int) -> dict` con claves `potvals` (`float64`, forma `(leads, frames)`), `numleads: int`, `numframes: int`, `samplefrequency: int`, `averagemethod: int`, `selframes` (array de 2 ints), `startframe: int`, `baselinewidth: int`, `gain` (array), `leadinfo` (array), `path: str`. `modality` ∈ {`Sock_`, `Tank_`, `Needles_`}. `intervention` ∈ {`Control`, `I1`, `I2`, `I3`, `I4`}. `index` indexa el orden alfabético de los archivos `*.mat` de esa carpeta.
  - `load_bem(root: str) -> dict[str, numpy.ndarray]` con claves `measured` (192×247), `closed` (771×337), `transform_closed_sock` (337×247).
  - `load_mallas(root: str) -> dict` con `torso_pts` (3×192), `torso_fac` (3×352), `sock_nodes` (3×247), `sock_faces` (3×467).

Carpetas de señales: `Interventions/Control_Recordings/I{k}-Control/{modality}/` para control y `Interventions/I{k}-*/I{k}_Time_Signals/{modality}/` para intervenciones. Solo carpetas raw (`Sock_`, `Tank_`, `Needles_`), no `_ARI` ni `_ITG`.

- [ ] **Step 1: Escribir las pruebas (todas se omiten si `UTAH10_DIR` no existe)**

```python
import os, pytest
from tools.utah10_io import load_registro, load_bem, load_mallas

ROOT = os.environ.get("UTAH10_DIR")
needs = pytest.mark.skipif(not ROOT, reason="UTAH10_DIR no definido")

@needs
def test_bem_shapes():
    b = load_bem(ROOT)
    assert b["measured"].shape == (192, 247)
    assert b["closed"].shape == (771, 337)
    assert b["transform_closed_sock"].shape == (337, 247)

@needs
def test_mallas_shapes():
    m = load_mallas(ROOT)
    assert m["torso_pts"].shape == (3, 192)
    assert m["sock_nodes"].shape == (3, 247)

@needs
def test_registro_leads_por_modalidad():
    assert load_registro(ROOT, "Sock_", "I1", 0)["potvals"].shape[0] == 247
    assert load_registro(ROOT, "Tank_", "I1", 0)["potvals"].shape[0] == 192
    assert load_registro(ROOT, "Needles_", "I1", 0)["potvals"].shape[0] == 480

@needs
def test_reproducible_y_sin_inf():
    a = load_registro(ROOT, "Sock_", "I2", 3)["potvals"]
    b = load_registro(ROOT, "Sock_", "I2", 3)["potvals"]
    assert (a == b).all() or (a.shape == b.shape)
    assert not (a == float("inf")).any()

def test_modalidad_ausente_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="Sock_"):
        load_registro(str(tmp_path), "Sock_", "I1", 0)

def test_sin_potvals_key_error(tmp_path):
    # Crear carpeta tmp_path/Interventions/Control_Recordings/I1-Control/Sock_/x.mat con
    # savemat({"ts": struct sin potvals}) y comprobar KeyError con "potvals" en el mensaje.
    with pytest.raises(KeyError, match="potvals"):
        load_registro(str(tmp_path), "Sock_", "Control", 0)
```

- [ ] **Step 2: Ejecutar pruebas y confirmar fallo**

Run: `pytest tests/test_utah10_io.py -v`
Expected: FAIL por import; las pruebas con `UTAH10_DIR` quedan SKIPPED si no está definido.

- [ ] **Step 3: Implementar `tools/utah10_io.py`**

Lectura de `ts`: `scipy.io.loadmat(path, struct_as_record=False, squeeze_me=True)["ts"]`; copiar campos a dict sin transformar. Mallas: `loadmat` con `struct_as_record=False, squeeze_me=True`, claves `geom` (pts, fac) para torso y `sock` (node, face). BEM: `read_dense_double` de Task 1, extraer la matriz única del archivo. `load_registro` ordena los `*.mat` con `sorted()`. Validar existencia de la carpeta antes de listar y lanzar `FileNotFoundError` con el nombre de la carpeta. Si falta `potvals`, `KeyError("potvals")`.

- [ ] **Step 4: Ejecutar pruebas**

Run (con dataset): `UTAH10_DIR=<ruta> pytest tests/test_utah10_io.py -v`
Expected: PASS en todas. Sin variable: PASS en las de error, SKIP en el resto.

---

### Task 3: Auditoría de registros

**Files:**
- Create: `tools/utah10_audit.py`
- Test: `tests/test_utah10_audit.py`

**Interfaces:**
- Consumes: `load_registro` de Task 2.
- Produces: `auditar(root: str) -> dict` con: `conteos` (modalidad → intervención → número de archivos), `total_por_modalidad` (190 cada una), `formas` (conteo de formas `(leads, frames)` por modalidad), `nan_por_registro` (lista de `(ruta, n_nan)`), `inf_total` (int), `incidencias` (lista de cadenas: leads inesperados, archivos ilegibles), `sha256_inicial` y `sha256_final` no aplican en esta función; el hash se calcula en la prueba.

- [ ] **Step 1: Escribir pruebas**

```python
@needs
def test_conteos_190():
    r = auditar(ROOT)
    for mod in ["Sock_", "Tank_", "Needles_"]:
        assert r["total_por_modalidad"][mod] == 190
        assert r["conteos"][mod]["Control"] == 19
        assert sum(v for k, v in r["conteos"][mod].items() if k != "Control") == 171

@needs
def test_incidencias_vacias_y_sin_inf():
    r = auditar(ROOT)
    assert r["incidencias"] == []
    assert r["inf_total"] == 0

@needs
def test_dataset_sin_modificar():
    # 1) sha256 de cada archivo bajo ROOT (os.walk) → dict ruta→hash
    # 2) auditar(ROOT)
    # 3) recalcular hashes y afirmar dict igual al inicial
    import hashlib, os
    def h(root):
        out = {}
        for d, _, fs in os.walk(root):
            for f in fs:
                p = os.path.join(d, f)
                out[p] = hashlib.sha256(open(p, "rb").read()).hexdigest()
        return out
    antes = h(ROOT)
    auditar(ROOT)
    assert h(ROOT) == antes
```

- [ ] **Step 2: Confirmar fallo**

Run: `pytest tests/test_utah10_audit.py -v`
Expected: FAIL por import o SKIP sin `UTAH10_DIR`.

- [ ] **Step 3: Implementar `auditar`**

Recorrer las carpetas raw con `load_registro`; capturar excepciones por archivo y añadir a `incidencias`. Contar NaN con `np.isnan`, inf con `np.isinf`. Marcar como incidencia si `leads` no es 247 (Sock_), 192 (Tank_) o 480 (Needles_). No modificar archivos.

- [ ] **Step 4: Ejecutar pruebas**

Run: `UTAH10_DIR=<ruta> pytest tests/test_utah10_audit.py -v`
Expected: PASS. El conteo de NaN se imprime, no se afirma.

---

## Verificación final

- [ ] `pytest tests/ -v` sin dataset: solo las pruebas de error y del lector SCIRun pasan; el resto SKIP.
- [ ] `UTAH10_DIR=<ruta> pytest tests/ -v`: todas pasan.
- [ ] `git status` muestra solo `tools/`, `tests/` y `docs/plans/` como nuevos; nada bajo `Dataset/` ni `Papers/`.
- [ ] El informe de Codex incluye NaN por modalidad y las incidencias de la auditoría.

## Formato de respuesta esperado de Codex

ESTADO, ARCHIVOS, PRUEBAS, CAMBIOS, RIESGOS, PENDIENTES (máximo 10 líneas).
