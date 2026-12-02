# Informe preliminar: pilotos NSGA-II (29-11-2026)

Leyenda: 🟥 rojo = bloquea o contradice lo que asumíamos. 🟨 amarillo = incierto o pendiente. 🟦 azul = verificado con evidencia.

**Qué incluye:** solo las corridas ya hechas, todas con la semilla 0. Las curvas por generación, el hipervolumen y la variabilidad entre semillas irán en el informe completo, cuando terminen las 20 corridas por variante.

**Datos y protocolo:**
- Utah-2002 y BEM medida de 192×599.
- Validación externa dejando un grupo fuera (Control, I1, I2, I3): el grupo de prueba no participa ni en la optimización ni en la elección de λ.
- Métrica: RE = ‖x̂ − x‖ / ‖x‖ sobre todos los frames del grupo.
- Figuras regenerables con `python -m tools.figuras_preliminares`.

## 1. Frente de Pareto con 2 objetivos (RE, K)

![Frente 2 objetivos](resultados/figuras/pre_frente_2obj.png)

**Configuración:** genoma de 192 bits, NSGA-II con población de 100 y 300 generaciones. La población inicial incluye las soluciones de voronoi, dopt e híbrido para K = 16, 32, 64 y 96. La línea azul es el frente sobre los grupos de entrenamiento. Los puntos naranjas son esos mismos individuos evaluados en el grupo de prueba.

🟦 **NSGA-II supera al híbrido y a voronoi en el grupo de prueba, en los 4 pliegues y con todos los K.** RE medio en prueba:

| K | NSGA-II | Híbrido | Voronoi |
|---|---|---|---|
| 16 | 0.480 | 0.583 | 0.570 |
| 32 | 0.445 | 0.487 | 0.506 |
| ≤64 | 0.434 | 0.458 | 0.470 |

Con los 192 electrodos el RE es 0.452.

🟦 **Cuántos electrodos hacen falta.** Unos 15 bastan para igualar al híbrido con 32. Con 18–29 se iguala a los 192 en 3 de 4 pliegues; en I1 el mejor queda en 0.493, contra 0.490 con los 192.

🟥 **Los K de la tabla anterior se eligieron mirando el grupo de prueba.** Describen el frente, pero no son un método de selección válido. Falta un criterio para fijar K usando solo entrenamiento.

🟨 **El frente se detiene en K ≈ 55–63.** Con más electrodos el RE sube, y unos 130 canales quedan fuera en cada pliegue. En Control el RE de prueba es más bajo que el de entrenamiento: ese grupo es más fácil de reconstruir.

## 2. Controles: ¿de dónde sale la ventaja?

![Controles](resultados/figuras/pre_controles.png)

🟦 **No es por canales malos.** Usé una regla fija sobre los grupos de entrenamiento: un canal es malo si su residuo `‖Y_i − A_i X‖/‖Y_i‖` es atípico o si se correlaciona poco con sus 4 vecinos geodésicos, con umbral de 3 desviaciones robustas (MAD).
- La regla quita entre 10 y 30 canales, casi siempre los mismos bloques (48–52, 132–137).
- Con los 192 el RE solo baja de 0.452 a 0.446, y el híbrido sin canales malos queda prácticamente igual.
- No hay canales muertos (RMS mínimo de 0.06). Los canales que NSGA-II descarta se parecen *más* a sus vecinos que los que conserva.

🟦 **Tampoco es la ponderación por densidad.** Probé Tikhonov ponderado, `min ‖W^½(A_S x − y_S)‖² + λ‖x‖²`, con pesos sin datos: el área de Voronoi geodésica o la distancia a los 4 vecinos. No mejora nada, y con pesos por área empeora (0.452 → 0.466 con los 192).

🟨 **Interpretación (hipótesis).** NSGA-II usa las señales, cosa que el híbrido no hace (solo ve A y D). Lo que aprende es qué zonas del torso concuerdan mejor con el modelo BEM para *este* corazón y *este* tanque. Esa información pasa de una intervención a otra porque los 4 grupos comparten geometría.

## 3. Robustez ante pérdida de electrodos

![Robustez](resultados/figuras/pre_robustez.png)

**Configuración:**
- El tercer objetivo es el RE de entrenamiento con un 20 % de electrodos perdidos, promediado sobre 5 patrones de pérdida con semillas fijas.
- λ se fija con el conjunto intacto y no se reajusta tras la pérdida.
- En prueba se mide con 20 patrones de pérdida aleatoria nuevos y con la pérdida informativa, que quita los electrodos de mayor apalancamiento. Ninguno de los dos se usó al optimizar.

🟦 **La ventaja se mantiene con fallos.** Con K=32 y pérdida aleatoria, NSGA-II de 2 objetivos da 0.465 contra 0.513 del híbrido. Es incluso mejor que el híbrido sin fallos (0.487).

🟦 **El tercer objetivo no aporta.** La pérdida degrada a todos los métodos más o menos igual: con K=32 el RE sube 0.020 en NSGA-II y 0.026 en el híbrido. La única mejora es mínima, con K≤64 y pérdida informativa (0.453 frente a 0.458), y la corrida cuesta unas 4 veces más.

## 4. Frente de Pareto con 3 objetivos

![Frente 3 objetivos](resultados/figuras/pre_frente_3obj.png)

Los dos RE están muy correlacionados a lo largo de todo el frente. El RE con pérdida queda siempre algo por encima del intacto, y la distancia es mayor cuando K es pequeño. Por eso el tercer objetivo apenas separa soluciones.

🟨 **Los 100 individuos acabaron en el frente en los 4 pliegues.** La población se satura: con 3 objetivos haría falta una población más grande para refinar el frente.

## 5. Pendiente

- 🟨 **En curso: 5 semillas por variante.** Darán las curvas de hipervolumen, RE y K por generación con boxplots, los cortes del frente 3D por bandas de K y la variabilidad del RE de prueba entre semillas.
- 🟥 **Generalización a otra geometría sin probar.** Hace falta Utah-10-03-02, que no está en esta máquina.
- 🟥 **Criterio para elegir K sin usar la prueba.** Por ejemplo, validación interna dejando un grupo fuera dentro del entrenamiento, o el codo del frente.

## 6. Geometría del individuo de menor RE del hall of fame

Script `python -m tools.analisis_simetria_hof` (resultados en `resultados/simetria_hof.json`, figuras `sim_*.png`). Marco: origen en el centroide de la jaula, z = eje largo. Cada índice se compara con 2000 subconjuntos aleatorios del mismo K sobre los mismos 192 electrodos. 20 individuos por variante (5 semillas × 4 pliegues); en 3obj son aproximados, porque su hall of fame no se guardó completo.

🟦 **Los electrodos se concentran en dos lóbulos laterales y en la altura del corazón.** Casi no se usan los de la línea media anterior y posterior ni los de las 3 filas inferiores. Distancia media al corazón y desplazamiento del centroide están por debajo de todo el nulo en los 20 individuos.

🟦 **Hay una simetría de orden 2 en el azimut.** El armónico m=2 supera el percentil 95 del nulo en 17 de 20 individuos, y m=1 y m=3 no. La simetría especular arriba/abajo y la puntual también salen altas, pero el layout casi no las cumple (residuo de emparejamiento de 41 y 45 mm contra 13 mm del plano sagital), así que no las tomo como evidencia.

🟨 **La simetría sagital es débil.** Contra giros aleatorios del mismo conjunto, solo 6 de 20 (2obj) y 11 de 20 (3obj) tienen p < 0.05. El consenso entre pliegues es más fuerte en un lóbulo (frecuencia 1.0 en z≈-50..0) que en el otro.

🟨 **Interpretación (hipótesis).** Dos lóbulos opuestos concuerdan con un campo dipolar visto desde el torso. No lo comprobé: faltan el mismo análisis con otra geometría (Utah-10-03-02) y la comparación con el híbrido.
