# Informe de estado: 29-11-2026

Leyenda: 🟥 rojo = bloquea o contradice lo que asumíamos, revisar antes de avanzar. 🟨 amarillo = incierto o pendiente de comprobar. 🟦 azul = verificado con evidencia, o decisión tomada.

Novedades respecto al 28-11: la sección 6 (optimización evolutiva con NSGA-II) y los próximos pasos actualizados (sección 7). Las secciones 1–5 no cambian.

## 1. Modelo directo (BEM) y correspondencia física

🟦 **Método validado en su propio dataset (Utah-2002).** Con la BEM medida de Dagoberto (192×599) y sus registros, `torso ≈ A · cage` da correlación mediana por instante de 0,995 (sesión 1) y 0,994 (sesión 2), con error relativo 0,11 y 0,13. Las permutaciones aleatorias dan entre −0,18 y 0,14. Además, la matriz `A` guardada en sus `.mat` coincide con el fichero de la BEM.

🟥 **Utah-10-03-02 no reproduce sus propias mediciones.** Con la BEM medida de 192×247:
- Control 0015: error relativo 1,49 sin escala, 0,83 con escala óptima, correlación 0,23.
- I1–I4: correlaciones entre 0,36 y 0,63; errores con escala entre 0,74 y 0,90.
- Un control con canales permutados da una correlación igual o superior en el caso de control.
- **Descartado:** un desfase temporal entre sock y tank. El mejor retardo es 0 frames en control y 1 en I1, y la correlación no cambia.

🟨 Hipótesis pendientes para 10-03-02: orden o geometría de los electrodos del sock distinta de la BEM; la BEM corresponde a otra configuración (la cerrada de 337 nodos no se puede probar porque no hay tank cerrado); o referencia eléctrica distinta.

🟥 **Lo que decía antes sobre el orden de nodos era demasiado optimista.** La prueba de correlación entre filas de la BEM y distancias geométricas era indirecta. Lo que vale es el residual directo, y en 10-03-02 falla.

## 2. Código de Dagoberto

🟦 **Triaje hecho, con respaldo tuyo.** Enviados a la papelera (recuperables con `gio trash`): `Plots/`, `Pfeifer/` (datos de otro dataset, no usados) y `Code/Plots/` (solo imágenes). Conservado: datos `Mats/`, mallas, BEM, `Docs/`, `configfile.json`, `.mlx` y `Scirun/tikhonov-inverse.srn5`.

🟥 **La red de SCIRun no es una solución validada.** Mezcla fuentes: el sock es de 10-03-02, la BEM es la cerrada de Utah-2002 (771×599) y la malla viene de KIT-20. Sirve como referencia del baseline Tikhonov, no como prueba de correspondencia.

🟨 Los `.mlx` y `utah.m` dependen de `structEcgiDataFromJSON`, que no está en el repo, y de rutas MATLAB Drive. No son ejecutables tal cual; se usan como documentación del procesado.

## 3. Datos y módulo de carga

🟦 **Módulo `tools/` implementado (Codex) y verificado por mí.** Sin dataset: 6 pasan, 9 se omiten. Con `UTAH10_DIR`: 15 pasan.

🟦 **Integridad y sincronización de 10-03-02:** 190 tripletes Sock/Tank/Needles emparejados (Control 19, I1 44, I2 44, I3 44, I4 39), mismo número de frames, 1000 Hz, 0 NaN, 0 inf, sin canales constantes.

🟥 **Etiquetas de `Runs.pdf` incorrectas o repetidas.** Ejemplos: `after_needles_11` (×2), `I2 … 350ms_120` (×2), `I3 … 350ms_50` (×2). Un registro etiquetado como control (`Ctrl_35ml_no pacing_1`) aparece en la intervención I4 (índice 204). Hay que resolverlo antes de cualquier partición.

🟨 **Dependencia entre registros.** Los controles `Ctrl_…_1` a `_6` se repiten entre intervenciones. Las particiones tienen que agrupar por sesión y control.

🟥 **Unidades no verificadas.** `potvals` puede estar en mV, pero ningún documento lo declara. Las BEM y las coordenadas de las mallas tampoco tienen unidades documentadas. No asumir mV ni mm en los cálculos.

## 4. Formulación matemática

🟦 **Demostrado** (revisado por mí y reproducido numéricamente en el informe de Codex):
- Reducción de traza al añadir un electrodo: `‖Σ_post(S) aᵢ‖² / (σ² + aᵢᵀ Σ_post(S) aᵢ)`.
- Ganancia de log det: `log(1 + σ⁻² aᵢᵀ Σ_post(S) aᵢ)`.
- `ρ_F(i)` es la diagonal de la matriz de influencia ridge.
- El log det es submodular. La traza, no: el contraejemplo es válido (ganancia 1,206 frente a 1,269).

🟥 **F1–F3 en `docs/formulacion_revisada.md` no coinciden con las definiciones aprobadas.** Aprobaste F1 = solo incertidumbre, F2 = solo geometría física, F3 = incertidumbre + geometría. El documento tiene F1 = suma de apalancamiento (física, y modular: ignora la redundancia), F3 = reducción de traza sin geometría, y ningún término usa la varianza epistémica del ensemble. **Hay que reescribirlas antes de avanzar.**

🟨 "Dimensionalmente demostrado" depende de unidades no verificadas. Codex afirmó que usó las skills del proyecto; no lo he comprobado en su informe.

## 5. Bibliografía (Fase 1)

🟦 **Citas comprobadas en PDF:** Adcock & Huang p. 1 (`y = Ax + e`), Verardo et al. p. 2–3 (Tikhonov), PhySense p. 5 (A-optimalidad como traza de la covarianza).

🟨 **Pendiente:** la verificación de las ocho fuentes (Deep Ensembles, LNO, OED bayesiano, Krause JMLR 2008, Voronoi geodésico, ECGI). La tarea de Codex `task-mx00174a-1fita6` no tiene resultados. Deep Ensembles (Lakshminarayanan 2017) no está en el índice ni se ha leído en texto completo.

🟨 **Tres consultas RAGFlow fueron rechazadas por la política del entorno.** Se usó `pdftotext` como alternativa; hay que indicarlo en la bibliografía final.

## 6. Optimización evolutiva (NSGA-II) sobre Utah-2002

**Configuración:**
- Genoma: 192 bits, uno por electrodo del torso. Población de 100 y 300 generaciones.
- Población inicial con densidades variadas, más las soluciones de voronoi, dopt e híbrido para K = 16, 32, 64 y 96.
- Dos variantes:
  - **2 objetivos:** RE de entrenamiento y K.
  - **3 objetivos:** se añade el RE de entrenamiento tras perder el 20 % de los electrodos, promediado sobre 5 patrones de pérdida con semillas fijas.
- Validación externa dejando un grupo fuera (Control, I1, I2, I3). El grupo de prueba no participa en la optimización ni en la elección de λ, que cada individuo elige con los 3 grupos de entrenamiento.
- 5 semillas × 4 pliegues = 20 corridas por variante. La semilla 0 reproduce exactamente las corridas piloto anteriores en los 8 casos.
- El RE se calcula de forma exacta a partir de `Y Yᵀ`, `Y Xᵀ` y la SVD de `A_S`; la prueba `tests/test_nsga2.py` lo compara contra una reconstrucción directa.
- Código: `tools/correr_nsga2*.py` y `tools/figuras_nsga2.py`. Datos: `docs/resultados/nsga2_*.json` y `docs/resultados/nsga2_historia/`. El informe preliminar con la semilla 0 es `docs/informe_nsga2_preliminar.md`.

### 6.1 Frente de Pareto con 2 objetivos

![Frentes de Pareto 2 objetivos](resultados/figuras/nsga2_pareto_2obj.png)

*Figura 1a.* Frentes de Pareto en el espacio de objetivos (RE de entrenamiento frente a K), semilla 0. El frente es el conjunto de individuos no dominados de la población en cada generación: 1, 10, 25, 50, 100 y 300, de azul claro a oscuro. En gris, la población final. El frente avanza rápido hasta la generación 50 y casi no se mueve después de la 100. La solución con más electrodos se queda en K ≈ 55–65: añadir más no baja el RE.

![Frente 2 objetivos](resultados/figuras/nsga2_frente_2obj.png)

*Figura 1b.* El mismo frente final, añadiendo el RE en prueba y las referencias:
- Línea azul: el frente de entrenamiento con la semilla 0. En gris, las semillas 1–4, que casi coinciden con ella.
- Puntos naranjas: esos mismos individuos evaluados en el grupo de prueba.
- Híbrido y voronoi: su RE en prueba con K = 16, 32, 64 y 96.
- Línea discontinua: los 192 electrodos.
- El eje y está recortado en 0.80.

🟦 **NSGA-II supera al híbrido en el grupo de prueba, en los 4 pliegues y con las 5 semillas.** RE medio de prueba sobre los 4 pliegues; para NSGA-II se da el rango entre semillas:

| K | NSGA-II 2 obj. | NSGA-II 3 obj. | Híbrido | Voronoi | 192 electrodos |
|---|---|---|---|---|---|
| 16 | 0.480–0.500 | 0.484–0.494 | 0.583 | 0.570 | 0.452 |
| 32 | 0.445–0.451 | 0.449–0.458 | 0.487 | 0.506 | 0.452 |
| ≤64 | 0.434–0.437 | 0.437–0.439 | 0.458 | 0.470 | 0.452 |

Cómo se eligió el individuo de NSGA-II para cada K: dentro de su frente, el de menor RE de entrenamiento (2 objetivos) o de menor RE de robustez en entrenamiento (3 objetivos), entre los que tienen K' ≤ K.

🟦 **Cuántos electrodos hacen falta (semilla 0).** Unos 15 igualan al híbrido con 32. Con 18–29 se iguala a los 192 en 3 de 4 pliegues; en I1 el mejor queda en 0.493, contra 0.490 con los 192.

🟥 **Los K de la tabla anterior se eligieron mirando el grupo de prueba.** Describen el frente, pero no son un método de selección válido. Falta un criterio para fijar K usando solo entrenamiento.

🟨 **El frente se detiene en K ≈ 55–80.** Con más electrodos el RE sube, y unos 130 de los 192 canales nunca entran en la solución más grande de cada pliegue. Además, los conjuntos elegidos son poco estables entre pliegues: con K=32, solo 10 electrodos se repiten en los 4.

### 6.2 ¿De dónde sale la ventaja? Controles

🟦 **No es por canales malos.** Con una regla fija sobre los grupos de entrenamiento (residuo del modelo directo o poca correlación con los 4 vecinos geodésicos, umbral de 3 desviaciones robustas):
- La regla quita entre 10 y 30 canales, casi siempre los mismos bloques (48–52, 132–137).
- Con los 192 el RE solo baja de 0.452 a 0.446, y el híbrido sin canales malos queda igual.
- No hay canales muertos. Los que NSGA-II descarta se parecen *más* a sus vecinos.
- Resultados en `docs/resultados/canales_limpios.json`.

🟦 **Tampoco es la ponderación por densidad.** Tikhonov ponderado con pesos solo geométricos (área de Voronoi geodésica o distancia a los 4 vecinos) no mejora; con pesos por área empeora (0.452 → 0.466 con los 192). Resultados en `docs/resultados/tikhonov_ponderado.json`.

🟨 **Interpretación (hipótesis).** NSGA-II usa las señales, cosa que el híbrido no hace (solo ve A y D). Lo que aprende es qué zonas del torso concuerdan mejor con el modelo BEM para *este* corazón y *este* tanque. Esa información pasa de una intervención a otra porque los 4 grupos comparten geometría.

### 6.3 Frente con 3 objetivos: proyecciones y cortes 2D

![Frentes de Pareto 3 objetivos](resultados/figuras/nsga2_pareto_3obj.png)

*Figura 2a.* Frente no dominado final (generación 300, semilla 0) en las tres proyecciones por pares; el color es el objetivo restante, con la misma escala en los cuatro pliegues. Las dos primeras columnas son casi iguales y en la tercera los puntos siguen la diagonal: los dos RE se mueven juntos, y lo que de verdad se intercambia es error contra número de electrodos.

![Cortes del frente 3D](resultados/figuras/nsga2_frente_3obj_cortes.png)

*Figura 2b.* Cortes del frente 3D por bandas de K (filas) y pliegue (columnas), con RE intacto frente a RE con 20 % de pérdida, ambos en entrenamiento. En naranja la semilla 0 y en gris las semillas 1–4. El cuadrado verde es el híbrido con el K de referencia de la banda. La línea punteada marca RE con pérdida = RE intacto.

![Proyecciones del frente 3D](resultados/figuras/nsga2_frente_3obj_proyecciones.png)

*Figura 3.* Proyecciones del frente 3D sobre (K, RE intacto) y (K, RE con pérdida), en entrenamiento.

![Frente 3D](resultados/figuras/nsga2_frente_3obj_3d.png)

*Figura 4.* El frente 3D completo con la semilla 0, solo como contexto; las figuras 2a y 2b son las que se pueden leer.

🟦 **En cada banda de K, todo el frente queda abajo a la izquierda del híbrido.** Es decir, es mejor en los dos RE a la vez. Los dos RE crecen casi juntos (los puntos van paralelos a la diagonal), así que el tercer objetivo separa muy pocas soluciones.

🟦 **La robustez sale casi gratis, y el tercer objetivo no aporta.**
- En prueba, con K=32 y pérdida aleatoria del 20 % (20 patrones no vistos al optimizar): 0.465 con 2 objetivos, 0.468 con 3 y 0.513 con el híbrido.
- Con pérdida informativa (quitar los de mayor apalancamiento), la variante de 3 objetivos solo gana con K≤64: 0.453 frente a 0.458.
- Cada corrida de 3 objetivos cuesta unas 5 veces más.

### 6.4 Convergencia: hipervolumen, RE y K por generación

**Cómo leer estas figuras:**
- Línea: la mediana de las 20 corridas (5 semillas × 4 pliegues) en cada generación.
- Cajas: cada 25 generaciones, la distribución entre esas 20 corridas (bigotes a 1.5 veces el rango intercuartil).
- Hipervolumen: sobre los objetivos de entrenamiento normalizados (RE, [RE con pérdida], K/192), con punto de referencia 1.1 en cada eje, calculado sobre la población completa de cada generación.

![Hipervolumen](resultados/figuras/nsga2_hv_vs_gen.png)

*Figura 5.* Hipervolumen frente a la generación. Los valores de 2 y 3 objetivos no son comparables entre sí.

![RE por generación](resultados/figuras/nsga2_re_vs_gen.png)

*Figura 6.* RE de entrenamiento del mejor individuo de cada generación. Por construcción suele ser uno con K grande.

![K por generación](resultados/figuras/nsga2_k_vs_gen.png)

*Figura 7.* Mediana de K entre los 100 individuos de cada generación.

🟦 **La convergencia es suficiente con 300 generaciones.**
- Con 2 objetivos, el hipervolumen mediano llega al 99 % de su valor final en la generación 79 (entre 61 y 105 según la corrida).
- Con 3 objetivos llega en la generación 148 (entre 88 y 180).
- De ahí a la generación 300, el RE mínimo mediano solo mejora unos 0.005 (de ~0.433 a 0.428).

🟦 **Las cajas anchas reflejan diferencias entre pliegues, no entre semillas.** Dentro de un mismo pliegue, el hipervolumen final varía apenas ±0.0003–0.0013 entre semillas. Entre pliegues varía unos 0.04, porque cada grupo de prueba implica un entrenamiento distinto. El resultado es muy estable frente a la semilla.

🟦 **K cae muy rápido.** La población pasa de un K mediano de unos 60 a unos 25 en menos de 10 generaciones y luego se estabiliza en ~25 (2 objetivos). Con 3 objetivos sigue bajando poco a poco hasta ~19.

🟨 **Con 3 objetivos, el hipervolumen de la población baja a veces.** Ocurre en el 16 % de las generaciones, aunque nunca más de 0.0001. La razón es que los 100 individuos quedan en el frente y NSGA-II tiene que recortar por distancia de hacinamiento. Es otro indicio de que la población de 100 se queda corta para 3 objetivos.

🟥 **Generalización sin probar.** Todo lo anterior es dentro del mismo corazón y del mismo tanque (4 intervenciones de un mismo experimento). Que NSGA-II generalice al grupo de prueba no garantiza que funcione con otra geometría, que es uno de los objetivos de la propuesta.

## 7. Próximos pasos (ordenados)

1. 🟥 **Generalización a otra geometría.** Conseguir Utah-10-03-02 en esta máquina y resolver antes su correspondencia (sección 1). Después, probar si los electrodos elegidos en un experimento sirven en el otro.
2. 🟥 **Elegir K sin usar la prueba.** Por ejemplo, validación interna dejando un grupo fuera dentro del entrenamiento, o el codo del frente. Solo con eso la tabla de la sección 6.1 sería un método reportable.
3. 🟥 Reescribir F1–F3 con las definiciones aprobadas (U(S) del ensemble, G(S) geométrico y su combinación). Decidir si NSGA-II entra como formulación o como referencia superior de lo que se puede lograr usando datos.
4. 🟥 Resolver las etiquetas de `Runs.pdf` y agrupar por sesión antes de particionar.
5. 🟨 Si se mantienen los 3 objetivos: probar una población de 200–300 o NSGA-III. Si no, quedarse con 2 objetivos, que ya da la robustez.
6. 🟨 Cerrar la bibliografía: el resultado de la tarea de Codex y la lectura de Deep Ensembles.
7. 🟨 Confirmar las unidades con el autor del dataset o con la documentación del experimento.
