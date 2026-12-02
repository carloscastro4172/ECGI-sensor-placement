# Protocolo B: pérdida de sensores espacialmente agrupada

Estado: **registrado antes de observar resultados**. Extensión posterior al protocolo original y a E2; no es un contraste confirmatorio preregistrado desde el inicio.

## Pregunta

Para el mismo número de sensores perdidos, ¿la degradación es mayor cuando las pérdidas forman una región geodésica contigua que cuando son aleatorias o informativas?

## Datos y partición (sin cambios)

- Mismos pliegues LOGO (Control, I1, I2, I3), mismos presupuestos K ∈ {16, 32, 64}.
- Selecciones: aleatorio con semillas 0–4 (como E2), voronoi, dopt, hibrido. El completo no se pierde en este protocolo.
- Distancias geodésicas D (192 × 192) entre electrodos, calculadas con `tools/seleccion_electrodos.py::distancias_geodesicas` sobre la malla del tanque.

## Pérdidas

Para cada selección S de tamaño K y tasa p ∈ {0,1; 0,2}:

- Número de sensores perdidos: n = ⌊p·K + 0,5⌋ (redondeo hacia arriba en el medio). Sensores efectivos: K − n.
- **Contigua (agrupada):** se eligen 5 centros c_j ∈ S con semillas fijas (12345 + j). Para cada centro se pierden los n electrodos de S más cercanos a c_j por distancia geodésica D; desempate por índice menor. Así la pérdida es una región contigua de la malla sobre S.
- **Aleatoria (control de presupuesto):** 5 subconjuntos de tamaño n de S, con semillas 12345 + j. Es el mismo protocolo que E2 (semilla 12345).
- **Informativa:** los n sensores de S con mayor apalancamiento ridge a_i^T (A_Sᵀ A_S + λ₀ I)⁻¹ a_i, con λ₀ el del criterio D. Un solo patrón determinista, como en E2.

## Reconstructor congelado

- SVD de A_{S∖L} sobre los sensores restantes, con λ fijo = λ_ind del set intacto (`comparacion_completa.json`, `principal.lambda`). No se reoptimiza λ tras la pérdida.
- Se comparan los sensores S∖L con el mismo λ que la selección intacta.

## Métricas

- RE y CC mediana espacial por instante en el grupo de prueba.
- Incremento ΔRE = RE(pérdida) − RE(intacto) por patrón.
- Exceso contiguo: ΔRE_contigua − ΔRE_aleatoria, con igual n, por método, K, pliegue y semilla (promedio de patrones).

## Regla de decisión (predefinida, descriptiva)

Sensible: el exceso contiguo medio de ΔRE sobre el aleatorio es ≥ 0,01 y positivo en al menos 3 de 4 pliegues. Se reportan las magnitudes aunque no se cumpla la regla, y el exceso frente a la pérdida informativa.

## Número de reconstrucciones (orientativo)

Por pliegue, método y K: aleatorio 5 semillas × 2 tasas × (5 contiguos + 5 aleatorios); otros tres métodos × 2 tasas × (5 + 5 + 1). Total del orden de 1000 reconstrucciones más las intactas.

## Salidas

- `docs/resultados/revision/b_perdida_geodesica.json`: patrones (índices perdidos), RE/CC por patrón, incrementos, excesos y decisión.
- Hash del commit de este protocolo registrado dentro del JSON.

## Limitaciones

Una sola geometría y un corazón. Los 5 centros y patrones son muestras de un espacio de posibles regiones, no todas las regiones. Patrones y semillas se comparten entre métodos cuando es posible para una comparación pareada.
