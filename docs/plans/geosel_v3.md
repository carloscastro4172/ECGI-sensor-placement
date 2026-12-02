# Plan GeoSel v3: manuscrito centrado en GeoSel

Nivel: 3 (crítico: decisiones científicas, nuevas ablaciones, figuras y texto). Rama: `paper-geosel-v3`.

## 1. Problema

El manuscrito v2 (`docs/paper_v2/articulo.tex`) presenta el selector como «híbrido», con un título y un resumen que prometen más de lo que muestran los resultados: equivalencia con 64 aleatorios, NSGA-II «iguala» al completo, calibración «corregida» al 50 %, red probabilística en el resumen, cifras de geometría con dos poblaciones distintas y unidades mm no verificadas. Las auditorías del 2 de diciembre (`docs/paper/review/`) registran cada punto.

El autor aprobó (mensaje 3518): GeoSel como nombre oficial; título «GeoSel: selección geodésica e informativa de electrodos para imagen electrocardiográfica con mediciones dispersas»; correcciones D2, D3, D6, D8, D10; mm → «unidades de la malla»; rediseño de F2; figura compacta de calibración; ablaciones A y B; reproducibilidad; sin C–I; sin afirmaciones de superioridad, equivalencia o garantías no demostradas.

## 2. Causa raíz de los problemas de texto

Los textos heredaron conclusiones de E1–E3 antes de que se verificaran contra los JSON, y las tablas se editaron a mano, de modo que `tools/tablas_paper_v2.py` ya no reproduce el manuscrito.

## 3. Decisiones aprobadas (resumen operativo)

| ID | Decisión | Verificación |
|---|---|---|
| D2 | NSGA-II frente al completo: 0,4486 frente a 0,4520 (media de 5 semillas × 4 pliegues); descripción sin equivalencia; I1 peor en 5/5 | `revision/e1_nsga2_vs_completo.json` |
| D3 | Conformal: IS de 0,50–0,51 a 0,31–0,34 al 50 %; ningún nivel cumple la regla | `revision/e3_calibracion.json` |
| D6 | Corregir solo la contradicción BEM «pendiente» (líneas de introducción y discusión); no reescribir la introducción | `revision/e4_bem.json` |
| D8 | Red probabilística fuera del resumen; resultados negativos en la evaluación o anexo | `etapa2_diagnostico4.json` |
| D10 | Geometría NSGA-II: 20 selecciones del análisis principal (`geometria/validacion/resumen.csv`, 93,1), población nombrada; no mezclar con los 4 pliegues de la semilla 0 | `geometria/validacion/manifiesto.json` (confirmar protocolo) |
| Unidades | «unidades de la malla» en todo el texto y tablas | — |
| Factor 2 | Eliminar «ahorro factor dos»; reportar +0,008 de RE y el comportamiento por pliegues | `comparacion_completa.json` |

## 4. Experimentos autorizados

- **A (λ común).** Protocolo `docs/resultados/revision/protocolo_A_lambda_comun.md` (registrado, commit 5dbba92). Salida: `docs/resultados/revision/a_lambda_comun.json`.
- **B (pérdida geodésica).** Protocolo `docs/resultados/revision/protocolo_B_perdida_geodesica.md` (registrado, commit 5dbba92). Salida: `docs/resultados/revision/b_perdida_geodesica.json`.
- No ejecutar C–I. Ninguna nueva arquitectura.

## 5. Figuras

- **F1:** conservar los tres paneles (real, GeoSel 32, completo 192). Misma geometría, cámara, instante y escala. Sin mapas de error.
- **F2 (rediseño):** multipanel inspirado en PhySense: (a) candidatos sobre la geometría real; (b) celdas de Voronoi geodésicas; (c) electrodos elegidos por GeoSel; (d) ganancias D-óptimas de los candidatos de una celda representativa, con el elegido resaltado.
  - Regla de celda: la celda con más candidatos; empate, índice del centro más pequeño. Documentada en el pie y en el manifiesto.
  - La ganancia del panel (d) se calcula con la matriz de información M **en el momento de la elección de esa celda**, incluyendo los electrodos ya elegidos en celdas anteriores (como `tools/seleccion_electrodos.py::hibrido`).
  - La ecuación de ganancia marginal log(1 + aᵢᵀ M⁻¹ aᵢ) se explica en el texto y en el pie.
- **Calibración compacta:** cobertura nominal frente a empírica (panel a) e IS (panel b) para 50/90/95 %, I1, K=32, semilla 0. La tabla completa pasa a anexo si es redundante.
- Todas generadas por script con datos reales y manifiesto. Sin cajas administrativas, fondos grises ni elementos decorativos.

## 6. Reproducibilidad

- `tools/tablas_paper_v2.py` debe regenerar las tablas LaTeX; `tabla_bem.tex` y `tabla_geometria.tex` (hoy editadas a mano) pasan a generarse. Cualquier cifra que no salga del generador se elimina.
- Tests: suite completa. Los nueve tests omitidos dependen de `UTAH10_DIR`; se documenta su causa (dataset Utah-10 ausente) sin inventar resultados.
- Commits separados por tema, en la rama `paper-geosel-v3`.

## 7. Escritura

- Título y resumen en GeoSel, sin afirmaciones de superioridad, equivalencia, generalización clínica o garantías no demostradas.
- Cada sección responde una pregunta científica. Las ecuaciones se explican por su función en el método.
- Resultados negativos y limitaciones se mantienen. Español. Sin revista, autoría, afiliación, financiación ni declaraciones inventadas.

## 8. Tareas y dependencias

| # | Tarea | Responsable | Depende de | Archivos |
|---|---|---|---|---|
| T1 | Ablación A | Codex | Protocolo A (hecho) | `tools/revision_a_lambda_comun.py`, `tests/test_revision_a.py`, `docs/resultados/revision/a_lambda_comun.json` |
| T2 | Ablación B | Codex | Protocolo B (hecho) | `tools/revision_b_perdida_geodesica.py`, `tests/test_revision_b.py`, `docs/resultados/revision/b_perdida_geodesica.json` |
| T3 | F2 rediseñada y figura compacta de calibración | Codex | — | `tools/figuras_geosel_v3.py`, `tests/test_figuras_geosel_v3.py`, `docs/paper_v2/figuras/` |
| T4 | Sincronizar generador de tablas | Codex | D10 | `tools/tablas_paper_v2.py`, `tests/test_tablas_v3.py`, `docs/paper_v2/tablas/` |
| T5 | Texto: título, resumen, correcciones D2, D3, D6, D8, D10, unidades, factor 2 | Claude | T1–T4 (cifras finales) | `docs/paper_v2/articulo.tex` |
| T6 | Compilación, revisión visual de páginas, comparación con el manuscrito anterior | Claude | T5 | `docs/paper_v2/articulo.pdf`, informe |
| T7 | Suite de tests y documentación de omitidos | Codex | T1–T4 | `docs/paper_v2/validation_report.md` |
| T8 | Matriz de afirmaciones actualizada | Claude | T1–T6 | `docs/paper/review/claim_evidence.md` |

T1 y T2 tocan archivos distintos; T3 y T4 también. No se ejecutan dos agentes sobre el mismo archivo.

## 9. Criterios de aceptación

- A y B se ejecutan sin cambiar los protocolos registrados. Si la implementación necesita un cambio, se detiene y se informa antes de ejecutar.
- Cada cifra del texto y de las tablas sale de un JSON o CSV, por generador o por cita con ruta y clave.
- Cero contradicciones entre resumen, resultados, tablas y figuras (incluidas «pendiente» frente a E4 y «corrige» frente a la regla).
- Figuras revisadas en PNG y en PDF a tamaño de columna; sin superficies vacías.
- Tests aprobados; omitidos documentados.

## 10. Riesgos

- λ común puede cambiar la ordenación: se reporta tal como salga, con la regla descriptiva.
- Pérdida contigua depende de la elección de centros; se reportan los 5 patrones, no el mejor.
- F2 (d) necesita la celda y la matriz de información correctas; el test debe recalcular la ganancia de forma independiente.
- Los números de D10 pueden no corresponder al protocolo registrado: si no coinciden, parar y reportar.
