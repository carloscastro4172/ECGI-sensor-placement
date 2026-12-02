# Plan: figuras y tablas v3 del manuscrito (docs/paper_v2)

## Problema
El revisor del borrador v2 indica que F1, F2, F4, F5 y F6 no se entienden. F3 y F5 y F6 se deben mostrar como tablas. F4 debe incluir NSGA-II. El método híbrido se llama **GeoSel** en el manuscrito original (`docs/paper/articulo.tex`, contribución 1 y propuesta), y debe usarse ese nombre en figuras, tablas y texto del cuerpo.

## Decisiones (del usuario y de la sesión)
- El híbrido se nombra **GeoSel** en todas las figuras y tablas. La definición no cambia: celdas k-centros geodésicas + elección D-voraz por celda.
- F1: se rehace con **gmsh** (la figura actual es ilegible). Se quita el panel "Error absoluto". Tres paneles: real, GeoSel K=32, completo 192, con una escala de color común. Pie con run, frame y regla de selección.
- F2: se cambia el enfoque. Panel a: 32 celdas con colores bien separados y centros numerados por orden de elección. Panel b: zoom a tres celdas vecinas con la ganancia D de cada electrodo candidato y el elegido marcado.
- F3 → **tabla** (`docs/paper_v2/tablas/tabla_bem.tex`), generada desde `docs/resultados/revision/e4_bem.json`.
- F5 → **tabla** (`docs/paper_v2/tablas/tabla_geometria.tex`), generada desde `docs/resultados/geometria/metricas.csv`, K=32.
- F6 → **tabla** (`docs/paper_v2/tablas/tabla_calibracion.tex`), generada desde `docs/resultados/revision/e3_calibracion.json`, versión corregida (α = 1 − nominal), con IC95 del bootstrap.
- F4 (3 paneles): a) RE frente a K con NSGA-II (K ∈ {16, 32, 64}, media de 5 semillas con puntos por pliegue, regla de E1); b) CC frente a K con NSGA-II (CC calculada a partir de los índices y λ guardados en `nsga2_historia/`; no es un experimento nuevo); c) pérdida informativa **sin** NSGA-II (no se evaluó con pérdida; se dice en el pie).
- La introducción del manuscrito no se modifica. El resumen vuelve a la versión original de `docs/paper/articulo.tex` (lo hace el orquestador, no Codex).

## Archivos
- `tools/figuras_f1_gmsh.py` (nuevo): render gmsh de F1. Usar `gmsh.initialize(['', '-nopopup'])`, `gmsh.fltk.initialize()` y `gmsh.write` (PNG/PDF con `DISPLAY` activo; verificado).
- `tools/figuras_paper_v2.py`: reescribir `figure2` (F2) y `figure4` (F4); quitar F3, F5 y F6 de figuras (pasan a tablas); cambiar la etiqueta "Híbrido" por "GeoSel" en leyendas. No cambiar F1 aquí (lo hace `figuras_f1_gmsh.py`).
- `tools/tablas_paper_v2.py` (nuevo): genera las tres tablas `.tex` en `docs/paper_v2/tablas/`, con cifras en formato español (coma decimal).
- `tests/test_figuras_v3.py` (nuevo): pruebas de F1 (regla del frame), F4 (NSGA-II CC y RE reproducen el valor de E1 para la semilla 0, tolerancia 1e-6) y tablas (los valores impresos coinciden con los JSON).
- `docs/paper_v2/figuras/manifiesto.json`: actualizar con las fuentes y cifras de cada figura y tabla.

## Tareas
1. F1 con gmsh (sin panel de error).
2. F2 nuevo enfoque (celdas + zoom con ganancias).
3. F4 con NSGA-II y nombre GeoSel.
4. Tablas F3, F5, F6 desde JSON/CSV.
5. Pruebas y manifiesto.

## Criterios de aceptación
- Cada figura se revisa como PNG de vista previa y se describe qué se ve; si no se entiende, se corrige.
- F4: NSGA-II aparece en a y b; el pie dice explícitamente que c no incluye NSGA-II.
- Las tablas reproducen las cifras de los JSON/CSV con la precisión del manuscrito; nada escrito a mano.
- Sin cambios en `docs/paper/`, `Papers/`, `docs/resultados/` ni JSON existentes.

## Pruebas
`UTAH2002_DIR=Dataset/Utah-2002-05-15 /home/carlos/.venvs/ecgi/bin/python -m pytest -q tests/test_figuras_v3.py tests/test_figuras_f3_bem.py tests/test_figuras_paper_v2.py tests/test_seleccion.py tests/test_protocolo.py`

## Riesgos
- gmsh necesita `DISPLAY` (disponible: `:0`). Si falla, se usa matplotlib y se dice.
- La unidad del potencial (F1) no está declarada en el dataset; se dice en la figura.
- NSGA-II K=96 no se analiza con la regla de E1; no se incluye.
