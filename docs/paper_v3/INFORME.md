# Informe de validación: manuscrito GeoSel (v3)

Documento técnico de trazabilidad. Los detalles de auditoría no forman parte del artículo.
Fuentes de todas las cifras: JSON/CSV en `docs/resultados/`, generados por los scripts indicados.

## 1. Auditoría de las ablaciones A y B

Se revisó el código contra los protocolos registrados en los commits `5dbba92` (registro) y `2d682c4` (erratum de la definición de RE en A, anterior a cualquier resultado de A).

**Ablación A (λ común), `tools/revision_a_lambda_comun.py`.**
- La elección de λ común minimiza la media, sobre los tres grupos de entrenamiento, del RE de Frobenius por grupo, con K=192 (regla de `elegir_lambda_grupos`). Se verificó que los λ coinciden con los de `utah2002_protocolo.elegir_lambda_grupos` en los cuatro pliegues.
- El grupo de prueba se excluye de la selección de λ (test `test_lambda_comun_no_usa_grupo_de_prueba`).
- El test `test_lambda_comun_usa_frobenius_por_grupo_no_media_por_instante` usa un ejemplo buscado con semilla fija donde el argmin de Frobenius difiere del argmin de la media por instante; distingue ambos objetivos.
- La primera ejecución de A, hecha por un job de Codex, definía RE por instante y quedó bloqueada por instantes con referencia nula (0/0). Esa salida no se usó. A se reescribió con la regla registrada y se reejecutó.
- No hay registros inválidos: A evalúa 276 reconstrucciones (3 K × [20 semillas × 4 pliegues de aleatorio + 3 métodos deterministas × 4 pliegues]), todas conservadas.

**Ablación B (pérdida geodésica), `tools/revision_b_perdida_geodesica.py`.**
- Clusters geodésicos reales: los n electrodos de S más próximos en distancia geodésica a un centro c ∈ S (5 centros, semillas 12345+j), con desempate por índice.
- Número de pérdidas: `n = round(pK)`. Para K ∈ {16, 32, 64} y p ∈ {0,1; 0,2} no hay empates, así que coincide con `floor(pK+0,5)` del código y con `round(pK)` de E2.
- λ congelado con el del conjunto intacto; control aleatorio del mismo n; patrón informativo = top-n apalancamiento ridge con λ0.
- B evalúa 2112 reconstrucciones. Reejecutada, reproduce la salida idéntica.
- **Discrepancia conocida:** la línea de conteo del protocolo B para el patrón informativo del selector aleatorio no coincide con el código. El código sigue el texto principal (un patrón informativo por combinación método, K, semilla y p). El protocolo registrado no se modificó.
- **Disclosure:** el selector aleatorio de B usa 5 semillas (no 20, como la tabla principal).

## 2. Resultados de las ablaciones

**A. Regularización común** (`docs/resultados/revision/a_lambda_comun.json`; tabla `tab:regularizacion`).
- λ común por pliegue: Control 1,47·10⁻⁴; I1, I2, I3 2,15·10⁻⁴.
- RE medio con λ individual → con λ común: GeoSel 0,583 → 0,598 (K=16), 0,487 → 0,505 (K=32), 0,458 → 0,470 (K=64). Voronoi, D-óptimo y aleatorio también suben (+0,004 a +0,021 en todos los casos).
- Diferencia media GeoSel − Voronoi: K=16 +0,0136 → +0,0156; K=32 −0,0191 → −0,0142; K=64 −0,0113 → −0,0062. Ninguna media cambia de signo.
- Pliegues que sí cambian de orden: Control con K=16 (−0,009 → +0,004); I2 con K=32 (−0,001 → +0,004).
- Regla registrada: sensible en K=16 y K=32 (3 de 4 pliegues con |ΔRE_GeoSel| ≥ 0,01), no en K=64 (2 de 4).

**B. Pérdida geodésica frente a aleatoria** (`docs/resultados/revision/b_perdida_geodesica.json`; tabla `tab:perdida-geodesica`). Exceso = ΔRE contigua − ΔRE aleatoria, media entre pliegues:

| K | p | GeoSel | Aleatorio | Voronoi | D-óptimo |
|---|---|---|---|---|---|
| 16 | 0,1 | +0,0093 (3/4) | +0,0015 (4/4) | +0,0144 (3/4) | +0,0104 (4/4) |
| 16 | 0,2 | +0,0351 (4/4) | +0,0148 (4/4) | +0,0376 (4/4) | +0,0092 (4/4) |
| 32 | 0,1 | −0,0043 (0/4) | −0,0005 (2/4) | −0,0066 (0/4) | +0,0092 (4/4) |
| 32 | 0,2 | −0,0111 (1/4) | +0,0058 (4/4) | +0,0226 (4/4) | +0,0145 (4/4) |
| 64 | 0,1 | +0,0089 (4/4) | +0,0037 (3/4) | +0,0107 (3/4) | −0,0007 (2/4) |
| 64 | 0,2 | +0,0352 (4/4) | +0,0195 (4/4) | +0,0392 (4/4) | +0,0072 (3/4) |

Regla registrada (exceso medio ≥ 0,01 y ≥ 3 de 4 pliegues positivos): GeoSel es sensible solo con K=16 p=0,2 y K=64 p=0,2.

Con K=32 y p=0,2, RE final: GeoSel contigua 0,515 (intacto 0,487), aleatorio 0,553, Voronoi 0,568, D-óptimo 0,584.

## 3. Figuras

- **F1** (`tools/figuras_f1_gmsh.py`): muestra el frame 502 del registro Control, run 3, con el real y las reconstrucciones de los cinco selectores a K=32 (aleatorio y NSGA-II con semilla 0) y del arreglo completo, con escala común, más un panel h con el RE del frame y la mediana del registro. Regla de frame: el que tiene el RE medio entre las seis reconstrucciones más cercano a la mediana de ese promedio en todos los frames; no depende de ningún método. La versión anterior usaba el frame 197 elegido por el arreglo completo; en ese frame GeoSel salía mejor que el completo, lo que la hacía engañosa. Las reconstrucciones se ven parecidas a simple vista en escala común; las diferencias de RE (0,54 a 0,73 en el frame) están en el panel h, no en las imágenes.
- **F2** (`tools/figuras_geosel_v3.py`): (a) candidatos sobre la malla real; (b) celdas geodésicas; (c) electrodos elegidos en azul y celda de (d) en naranja; (d) ganancias D de los candidatos de la celda, con el elegido en rojo. Regla de celda: la de mayor número de candidatos, con empate por índice de centro menor. Celda 5 (0-based), centro 7, 12 candidatos; elegido índice 4 con ganancia 0,6203. Los tests comprueban que el elegido es el máximo de las ganancias calculadas de forma independiente con la M acumulada, y que el conjunto final coincide con `hibrido`.
- **F6** (`tools/figuras_geosel_v3.py`): banda gris de ±0,05 alrededor de la diagonal (primera condición de la regla). Las barras son IC95 bootstrap por runs. El pie dice que ninguna combinación cumple las dos condiciones.
- Las figuras F2 y F6 se escriben en `docs/paper_v3/figuras/`. **Disclosure:** antes de este cambio se escribieron también en `docs/paper_v2/figuras/` (archivos `F2_geosel.pdf` y `F6_calibracion_compacta.pdf`, que el manuscrito v2 no usa). Se dejan ahí sin tocar el manuscrito v2.

## 4. Calibración (resultado negativo)

Cobertura y IS en I1, K=32, semilla 0 (`docs/resultados/revision/e3_calibracion.json`):
- 50 %: gaussiano cubre 0,90–0,92 (IS 0,50–0,51); conformal cubre 0,53–0,55 (IS 0,31–0,34); IC bootstrap por runs excluye 0,50 en los cuatro selectores.
- 90 %: gaussiano 0,98–0,99 (IS 1,14–1,18); conformal 0,97 (IS 0,92–0,97).
- 95 %: ambos 0,99; IC excluye 0,95.
- Regla registrada (|cobertura − nominal| ≤ 0,05 y IC incluye el nominal): **no se cumple en ningún nivel ni selector**. Sí se cumple la primera condición en el conformal al 50 % y en todos los métodos al 95 %.

## 5. Comparación con el manuscrito previo (`docs/paper_v2/articulo.tex`, sin modificar)

- Método: el manuscrito previo lo llamaba «híbrido»; v3 usa el nombre GeoSel y describe sus pasos.
- Se eliminó la frase de «factor dos» sobre GeoSel con 32 frente a aleatorio con 64. v3 reporta la diferencia de 0,008 y el comportamiento por pliegue.
- La red probabilística pasa del cuerpo al anexo, con su diagnóstico pendiente.
- Se añadieron las ablaciones A y B, registradas antes de ejecutarlas.
- La calibración se describe con cobertura por nivel y selector, y se declara el resultado negativo.
- NSGA-II se describe con 20 subconjuntos (5 semillas × 4 pliegues) en la geometría, sin el valor de una sola semilla.
- Las tablas se generan desde JSON/CSV con `tools/tablas_paper_v2.py`; ninguna cifra se escribe a mano.

## 6. Claims sostenidos y no sostenidos

**Sostenidos por los resultados (un corazón, cuatro grupos, 29 registros):**
- GeoSel con K=32 tiene menor RE medio que el aleatorio con K=32 en los cuatro pliegues (0,487 frente a 0,529).
- GeoSel con K=32 es 0,008 mayor que el aleatorio con K=64 en media y peor en tres de cuatro pliegues.
- El arreglo completo (0,452) es mejor que GeoSel con K=32 en los cuatro pliegues.
- NSGA-II (con datos de entrenamiento) tiene menor RE medio que GeoSel para K ∈ {16, 32, 64}, y cubre peor el torso (93,1 frente a 73,4 de media).
- Con pérdida informativa del 20 %, GeoSel sube a 0,504 frente a 0,578 del aleatorio, en las 12 combinaciones K × p mejor que el aleatorio en media y en los cuatro pliegues.
- La calibración de los intervalos no cumple la regla registrada en ningún nivel.
- La ventaja de GeoSel frente a Voronoi con K=32 depende de λ: baja de 0,019 a 0,014 con λ común.

**No sostenidos o solo parcialmente:**
- Superioridad general de GeoSel: no. Voronoi tiene menor error con K=16 y mejor cobertura.
- Robustez a pérdida contigua en general: no. Depende de K y p.
- Equivalencia entre GeoSel con 32 y aleatorio con 64: no; hay diferencia de 0,008, peor en tres de cuatro pliegues.
- Generalización a otros corazones, geometrías u operadores: no evaluada. Los cuatro grupos son del mismo corazón.
- Validación frente a un sujeto real: no; la matriz BEM independiente es una verificación numérica.
- Cobertura calibrada: no.

## 7. Tests y reproducibilidad

- Suite completa: `UTAH2002_DIR=Dataset/Utah-2002-05-15 pytest -q` → **131 passed, 9 skipped**. Los 9 skipped requieren `UTAH10_DIR` (Utah-10-03-02 no está en la copia local); no hay resultados de Utah-10 en el manuscrito.
- Corrección de tests: `test_bem` ahora lee los tres archivos separados; `test_geometria` ya no está omitido (usa los 20 subconjuntos de NSGA-II); se añadió `test_ablaciones_coinciden_con_json`; `test_manifiesto` apunta a `docs/paper_v3/figuras`; se añadió la comprobación del máximo de ganancia de F2.
- Tablas: `python -m tools.tablas_paper_v2` escribe en `docs/paper_v3/tablas/`.
- Compilación: `latexmk -pdf articulo.tex` en `docs/paper_v3/`; 9 páginas, sin referencias indefinidas. Queda un aviso de 7,5 pt de desbordamiento en un párrafo de trazabilidad del anexo.
- Revisión visual de las 9 páginas: F1, F2, F6 y las tablas se revisaron en PNG. Corregidos: rutas que desbordaban el margen, tablas con «− −» en los rangos de NSGA-II, pies de figura recortados.

## 8. Pendiente

- Autores, afiliaciones, contribuciones, financiación, conflictos, licencia y declaración de uso de IA: marcados con `\todo`; no se inventaron.
- Referencias: Mayorca-Torres, Verardo, Adcock y Huang, y PhySense tienen `\todo` por datos bibliográficos no confirmados.
- Anexo de red probabilística: `\todo` para auditar el JSON de diagnósticos (K y baseline) antes de incorporar cifras.
- No se volvió a verificar en esta fase el texto de incertidumbre sobre δ = 0,1 y ν² = 10⁻³ ni la afirmación de la separación parcial de runs; vienen de fases anteriores.
- Discrepancia de conteo en el protocolo B (sección 1).
- No se decidió la revista.
- La copia en `~/Downloads` se hace al compilar; no se modificó ningún otro archivo fuera de `docs/paper_v3/`, `tools/`, `tests/` y los JSON/CSV de revisión.

## 9. Commits e identidad

Commits en `paper-geosel-v3` con `git -c user.name="Claude" -c user.email="noreply@anthropic.com"`. La configuración personal de git no se modificó. Los archivos `__pycache__` ya estaban modificados en el árbol y no se incluyen. `docs/paper/` (borrador anterior con cambios sin confirmar) y `docs/paper_v2/` (versión previa) no se incluyen en los commits. Los PDF están excluidos por `.gitignore`.
