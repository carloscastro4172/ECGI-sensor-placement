# Estado del arte: selección de electrodos de torso para el problema inverso (ECGI)

Búsqueda del 2026-12-03. Un solo revisor; selección por título y resumen, **sin leer textos completos**. Etiquetas: **[E]** evidencia en el resumen, **[I]** interpretación, **[H]** hipótesis.

## Pregunta
¿Hay trabajos que seleccionen electrodos de torso para reconstruir potenciales epicárdicos, o parecidos, con (a) optimización evolutiva o multiobjetivo (error, K), (b) criterios voraces, D-óptimos o submodulares, o (c) robustez ante pérdida de sensores?

## Búsqueda
Fuentes: OpenAlex, Europe PMC, Semantic Scholar y citas hacia adelante (OpenAlex `cites:`) de Lux 1978, Bratislava 2024, Zhang 2024, Serinağaoğlu 2024 y Soler 2022. La API de arXiv no respondió; arXiv quedó cubierto solo a través de OpenAlex. No se consultaron IEEE Xplore, Scopus ni las actas de CinC por separado.

Cadenas principales (se resumen; Europe PMC con operadores booleanos):
- `(electrocardiographic imaging OR "inverse problem of electrocardiography" OR ECGI) AND ("number of electrodes" OR "electrode density" OR "electrode configuration" OR "lead selection" OR "electrode placement")` → 951.
- `("inverse problem" AND electrocardiograph*) AND ("genetic algorithm" OR "evolutionary" OR "NSGA")` → 18.
- `(electrocardiographic imaging OR "inverse electrocardiography") AND ("missing leads" OR "bad leads" OR "missing electrodes" OR "noisy leads" OR "lead interpolation")` → 54.
- `("body surface potential" OR BSPM) AND ("optimal electrode" OR "optimal lead" OR "lead selection") AND inverse` → 23.
- `("sensor selection" OR "sensor placement" OR "optimal experimental design") AND "inverse problem" AND (Tikhonov OR Bayesian) AND (greedy OR "D-optimal" OR submodular OR "A-optimal")` → 67.
- `("electrode selection" OR "electrode placement" OR "sensor layout") AND ("genetic algorithm" OR "multi-objective" OR NSGA) AND (EEG OR MEG OR "impedance tomography" OR "source localization")` → 179.
- OpenAlex (texto libre): "optimal electrode placement body surface potential mapping inverse problem", "lead selection body surface potential map", "genetic algorithm electrode selection electrocardiographic imaging", "NSGA-II electrode selection ECG", "greedy sensor placement Bayesian inverse problem optimal experimental design", "near-optimal sensor placements Gaussian processes submodular", "data-driven sparse sensor placement QR pivoting".

## Conclusión
**[E/I] No encontré un trabajo que haga lo mismo.** Falta la combinación: Pareto (error de reconstrucción, K) con un algoritmo evolutivo, señales de entrenamiento y validación dejando una intervención fuera, en ECGI de potenciales epicárdicos. «No lo encontré» no equivale a «no existe».

## Trabajos más cercanos

| Trabajo | Qué hace (según el resumen) | Relación |
|---|---|---|
| Gharbalchi No, Serinağaoğlu, Onak, Weber 2020, J Electrocardiol, doi:10.1016/j.jelectrocard.2020.02.017 | Parte de 192 electrodos y 23 estimulaciones ventriculares. Obtiene subconjuntos de 64 y 32 optimizados por conjunto de datos, y uno común a partir del histograma de selecciones. Con 64 iguala a los 192; con 32 las reconstrucciones salen ruidosas. | **[I] El más parecido.** Los 192 electrodos hacen pensar en el tanque de Utah (sin verificar). El resumen no dice qué optimizador usan. Tu NSGA-II con K≈32 da 0,445 frente a 0,452 con 192, lo que contrasta con su resultado de 32. |
| Soler, Moctezuma, Giraldo 2022, Sci Rep, doi:10.1038/s41598-022-15252-0 | Algoritmo genético para el mínimo subconjunto de electrodos EEG que conserve la precisión de localización de fuentes de la HD-EEG. | Mismo planteamiento en EEG. Sin verificar si usa NSGA-II. |
| Xie 2026, arXiv:2604.06534 (FOSSA) | Selección de sensores para PINN inversas por optimalidad de primer orden, aplicada a ECGI; evalúa la importancia con una sola PINN entrenada. | Paralelo con la parte de operador neuronal de la propuesta. |
| Alenany, Cheng 2022, arXiv:2209.02912 | Selección secuencial con procesos gaussianos sobre 352 electrodos; con 30 sensores, R²=94,4 % del QRS. | Reconstruye el mapa del torso, no el epicardio. |
| Bratislava 2024, Comput Biol Med, doi:10.1016/j.compbiomed.2024.109264 | Ubicaciones óptimas de 8 a 112 electrodos a partir de los valores singulares de la matriz BEM; localización de PVC con un dipolo. | Sin datos; familia de tu D-óptimo/híbrido. |
| Zhang et al. 2024, Comput Biol Med, doi:10.1016/j.compbiomed.2024.109247 (CinC 2024, doi:10.22489/cinc.2024.002) | Clustering espectral sobre 128 electrodos; recomienda 64 o más en FA persistente y 48 o más en paroxística. | Número mínimo de electrodos en ECGI, auricular. |
| Gao et al. 2026, Ann Biomed Eng, doi:10.1007/s10439-026-04072-2 | MNEP y MPME frente a una base por distancias, para imagen electrofisiológica uterina. | Criterios de autovalores sobre el mismo tipo de problema. |
| Lau et al. 2016, Sensors, doi:10.3390/s16060754 | 32 sensores MCG optimizados por el número de condición; quedan densos delante y detrás del corazón. | **[H]** Podría coincidir con tus lóbulos; comparar. |
| Parreira et al. 2020, J Electrocard, doi:10.1016/j.jelectrocard.2020.07.004 | Clínico: unos 143, 73 y 38 electrodos dan 85, 80 y 55 % de acuerdo con Carto. | Contexto clínico. |
| van der Graaf et al. 2015, Clin Res Cardiol, doi:10.1007/s00392-015-0891-7 | Posición óptima de 62 electrodos por simulación; configuración precordial concentrada. | Contexto. |

## Robustez ante pérdida de electrodos
- Serinağaoğlu, Bear, Bergquist et al. 2024, Physiol Meas, doi:10.1088/1361-6579/ad74d6: tanque con corazones de cerdo y perro, Tikhonov de orden 0, 6 configuraciones de canales malos; comparan quitarlos con 5 métodos de interpolación.
- Bear et al. 2020, CinC, doi:10.22489/cinc.2020.037: un electrodo con mal contacto degrada mucho la reconstrucción por MFS.
- **[I]** Solo se estudia el daño *después* de elegir los electrodos; no encontré selección que optimice la robustez. Tu tercer objetivo es nuevo, aunque en tus datos no aporte.

## Selección clásica de derivaciones (mapa del torso, sin problema inverso)
Lux 1978, TBME, doi:10.1109/tbme.1978.326332; Finlay et al. 2006, BMC Med Inform Decis Mak, doi:10.1186/1472-6947-6-9; Donnelly 2008, J Electrocard, doi:10.1016/j.jelectrocard.2008.02.004; Guillem et al. 2009, IEEE TITB, doi:10.1109/titb.2008.2011894 (al menos 23 derivaciones en FA); Feng et al. 2019, IEEE Access, doi:10.1109/access.2019.2949999. Los de Marhl 2025 (doi:10.3390/s25092706) llevan la selección secuencial a OPM-MEG.

## Metodología general (sección de trabajos relacionados)
- Joshi & Boyd 2009, relajación convexa, doi:10.1109/tsp.2008.2007095.
- Krause, Singh, Guestrin 2008, submodularidad y procesos gaussianos.
- Ranieri et al. 2014, FrameSense: voraz con garantía, doi:10.1109/tsp.2014.2299518.
- Manohar et al. 2018, pivoteo QR, doi:10.1109/mcs.2018.2810460.
- Alexanderian 2021, revisión de diseño óptimo bayesiano, doi:10.1088/1361-6420/abe10c.
- Aler & Galván 2015, multiobjetivo evolutivo de electrodos y filtros en BCI, doi:10.1016/j.eswa.2015.03.008.

## Huecos que cubre el trabajo (interpretación)
1. Pareto (error, K) con optimización evolutiva y señales de entrenamiento en ECGI de potenciales.
2. Validación dejando una intervención fuera, para medir transferencia entre condiciones; los cercanos optimizan por conjunto de datos o sin datos.
3. Comparación directa entre selección con datos y criterios sin datos sobre la misma geometría.
4. Robustez dentro del objetivo de selección.

## Limitaciones
Un revisor; título y resumen; sin texto completo; arXiv sin respuesta; sin Scopus ni IEEE Xplore; el resumen de Parreira y Gharbalchi llegó vía Semantic Scholar; RAGFlow no estaba conectado, así que no se cruzó con `Papers/`.

## Pendiente
- Leer el texto completo de Gharbalchi No 2020 (optimizador, ¿datos del tanque de Utah?, criterio de error) y de Soler 2022 (¿NSGA-II?, objetivos).
- Verificar los DOI de este archivo antes de citarlos en el manuscrito.
