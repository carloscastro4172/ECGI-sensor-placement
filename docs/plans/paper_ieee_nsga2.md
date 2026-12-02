# Plan: incorporar NSGA-II y Tikhonov ponderado al paper IEEE

Fecha: 2026-11-30. Commit de referencia de los resultados: `a62fde1`.
Nivel: 2 (intermedio). Investigación ya hecha; falta redactar, enlazar figuras y compilar.

## Problema

`docs/paper/articulo_ieee.tex` describe solo el criterio híbrido (Voronoi + D-óptimo por celda) y los criterios sin datos. Los resultados nuevos (NSGA-II, Tikhonov ponderado, control de canales malos, robustez) no están en el paper.

## Causa raíz de los cambios de framing

NSGA-II usa las señales de los grupos de entrenamiento. El contrato de `03_metodo.tex` dice que los selectores "no reciben señales ni etiquetas de grupo". Ese contrato deja de ser cierto para NSGA-II, así que no se puede mezclar en la misma tabla sin aclararlo.

## Decisiones (tomadas, revisar si el autor pide otra cosa)

1. **El híbrido sigue siendo el método propuesto sin datos**, con su garantía de submodularidad. NSGA-II se presenta como **variante con datos de entrenamiento** y como referencia superior, no como sustituto del método principal.
2. **Contrato de selectores**: se reescribe el párrafo de `03_metodo.tex` para separar selectores sin datos (A, D, K, semilla) y el selector con datos de entrenamiento (NSGA-II).
3. **K no se elige con el grupo de prueba.** Las comparaciones de NSGA-II contra híbrido y Voronoi se hacen **a K fijo**, y el texto dice que el frente en K es una descripción, no un criterio de selección de K. Esta limitación va en la discusión.
4. **Robustez**: solo se reportan los números verificados del JSON de 3 objetivos. No se compara contra el híbrido bajo pérdida hasta reconciliar dos cifras que no coinciden (ver riesgos).
5. **Sin demostraciones en el cuerpo.** Cualquier prueba nueva va a un anexo (memoria `feedback-proofs-in-appendix`).
6. **Evidencia**: cada número nuevo sale de un JSON de `docs/resultados/` y se cita el archivo. Lo no verificado se marca con `\todo{...}`, como el resto del bib.

## Cifras verificadas (usar tal cual, decimal con coma en el texto)

Todas son medias sobre los 4 pliegues externos, salvo que se indique otra cosa.

| Dato | Valor | Fuente |
|---|---|---|
| NSGA-II (2 obj., semilla 0), RE prueba K=16 / 32 / 64 | 0,480 / 0,445 / 0,434 | `canales_limpios.json` (`nsga2_16/32/64`) |
| Híbrido, RE prueba K=16 / 32 / 64 | 0,583 / 0,487 / 0,458 | tabla existente, `canales_limpios.json` |
| NSGA-II < híbrido en los 4 pliegues | K=16, 32 y 64 | `canales_limpios.json` |
| NSGA-II, 5 semillas (0–4), rango de la media por pliegue | K=16: 0,480–0,500; K=32: 0,445–0,451; K=64: 0,434–0,437 | `nsga2_hipervolumen.json` (`variabilidad_semillas_re_prueba`) |
| Frente: el mejor K≤96 es el de K≈64 (no hay solución con K=96) | frente se corta en K≈55–63 | `nsga2_piloto.json`, `nsga2_robusto.json` |
| Hipervolumen final, 2 obj. (mediana, Q1–Q3), ref 1,1 | 0,720 (0,712–0,727) | `nsga2_hipervolumen.json` |
| Hipervolumen final, 3 obj. (mediana, Q1–Q3) | 0,467 (0,458–0,477) | idem |
| Generación con 99 % del HV final | 2 obj.: 79; 3 obj.: 148 | idem |
| Tikhonov con pesos sin datos, RE medio plano / área / knn | K=16: 0,583 / 0,584 / 0,584; K=32: 0,487 / 0,490 / 0,489; K=64: 0,458 / 0,465 / 0,463; K=96: 0,460 / 0,471 / 0,461; K=192: 0,452 / 0,466 / 0,453 | `tikhonov_ponderado.json` (plano = híbrido sin pesos) |
| Control de canales malos (regla MAD=3), RE K=192 completo / limpio | 0,452 / 0,446 | `canales_limpios.json` |
| Control de canales malos, híbrido K=32 completo / limpio | 0,487 / 0,488 | idem |
| Robustez 3 obj., K=32, RE prueba intacto / pérdida aleatoria / pérdida informativa | 0,449 / 0,464 / 0,470 (medias de pliegues) | `nsga2_robusto.json`, entradas K=32 del frente |

Cifras **del informe, no verificadas en JSON** (no usar sin comprobar): "unos 15 electrodos bastan para igualar al híbrido con 32"; "18–29 igualan a los 192 en 3 de 4 pliegues"; "NSGA-II de 2 obj. con pérdida aleatoria 0,465 frente a 0,513 del híbrido".

## Archivos

- `docs/paper/articulo_ieee.tex`: resumen (una frase sobre NSGA-II con su límite), introducción (una frase), bibliografía (nueva entrada `nsga2`).
- `docs/paper/secciones/03_metodo.tex`: reescribir el párrafo de contrato de selectores; añadir subsección "Selección con datos de entrenamiento (NSGA-II)" con la configuración: genoma de 192 bits, población 100, 300 generaciones, población inicial con las soluciones de Voronoi, D-óptimo e híbrido para K=16, 32, 64, 96; objetivos RE de entrenamiento y K; λ elegido con entrenamiento; semillas 0–4.
- `docs/paper/secciones/04_experimentos.tex`: nuevas subsecciones de resultados para NSGA-II (frente a K fijo, semillas, hipervolumen), Tikhonov ponderado (tabla nueva o párrafo), control de canales malos (párrafo), robustez 3 obj. (párrafo). Una figura del frente RE frente a K (ver abajo).
- `docs/paper/secciones/05_discusion_conclusiones.tex`: discusión de NSGA-II como variante con datos, de por qué gana (hipótesis: aprende qué zonas del torso concuerdan con el BEM para este corazón; no contrastado), límite de K, y actualizar la conclusión.
- `docs/resultados/figuras/`: generar con `uv run --with matplotlib --with numpy python -m tools.figuras_preliminares` desde la raíz del repo. Produce `pre_frente_2obj`, `pre_controles`, `pre_robustez`, `pre_frente_3obj` en png y pdf. Usar `pre_frente_2obj` en el paper.
- NO tocar `anexo_a.tex`, `anexo_b_implementacion.tex`, `Papers/`.
- **Preservar** los cambios sin commitear de `secciones/02b_trabajos_relacionados.tex` y `secciones/declaraciones.tex`. Solo editar lo que la tarea exige y no revertir el resto.

## Tareas

1. Verificar en los JSON las cifras de la tabla anterior, en particular la de robustez (¿es 3 obj.? ¿qué semilla?) y el significado de `hv_final`, `generacion_99pct_hv_final` y `variabilidad_semillas_re_prueba` (revisar `tools/correr_nsga2_historia.py` y `tools/correr_nsga2_robusto.py`). Si una cifra no cuadra, dejarla fuera y reportarla.
2. Generar las figuras con el comando de arriba. Si falla por el estilo `~/.claude/skills/scientific-visualization/assets/publication.mplstyle` (no existe en esta máquina), resolverlo sin cambiar el script; reportarlo.
3. Editar las cuatro partes del paper según las decisiones. Mantener el estilo y los `\todo` existentes.
4. Añadir la entrada bib:
   `\bibitem{deb} K.~Deb, A.~Pratap, S.~Agarwal, T.~Meyarivan. A fast and elitist multiobjective genetic algorithm: NSGA-II. \emph{IEEE Trans.\ Evol.\ Comput.} 6(2), 182--197, 2002. DOI 10.1109/4235.996017. \todo{metadatos verificados en la web; texto completo no leído}`
5. Compilar: `cd docs/paper && latexmk -pdf -interaction=nonstopmode -halt-on-error articulo_ieee.tex`.
6. Revisar el PDF: sin `??` en referencias, sin `undefined references`, figuras dentro de la columna.

## Criterios de aceptación

- `latexmk` termina sin errores. No hay `??`, `Citation undefined` ni `Reference undefined` en `articulo_ieee.log`.
- Cada cifra nueva del texto aparece en la tabla verificada o se puede derivar del JSON citado. Las cifras no verificadas no entran.
- Ninguna frase dice que NSGA-II "es mejor" sin decir que es a K fijo, con datos de entrenamiento, y con 5 semillas.
- El resumen sigue en un párrafo y dice que la variante con datos es NSGA-II.
- Ninguna demostración nueva en el cuerpo.

## Pruebas

- Compilación con latexmk (criterio 1).
- Script de verificación fuera del repo (en la carpeta de scratchpad) que lea los JSON y compare con los números escritos en `04_experimentos.tex`. Reportar cuántos coinciden.

## Riesgos

- **Dos cifras de robustez no cuadran**: el informe dice 0,513 para el híbrido bajo pérdida y la tabla existente da +0,018 sobre 0,487 (≈0,505). No comparar contra el híbrido en pérdida hasta reconciliarlas. Reportarlo.
- **K en el grupo de prueba**: las tablas de frente a K fijo son válidas, pero elegir K "el mejor" con el grupo de prueba no lo es. Riesgo de sobreafirmar.
- **Solo 5 semillas** y **un animal**. El informe mencionaba 20 corridas; los JSON tienen 5. Decir 5.
- **Utah-10-03-02 no está disponible**: la generalización a otra geometría no se prueba.
- Figuras: el estilo no existe localmente. Puede obligar a generar las figuras sin estilo; reportarlo.

## Formato de resultado de Codex

ESTADO (COMPLETADO / PARCIAL / BLOQUEADO), ARCHIVOS, PRUEBAS (aprobadas / fallidas / omitidas), CAMBIOS, RIESGOS, PENDIENTES. Máximo 10 líneas.
