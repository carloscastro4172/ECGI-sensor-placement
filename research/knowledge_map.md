# Mapa de conocimiento — Research-Papers

Cada afirmación marcada **[E]** es evidencia recuperada de RAGFlow (dataset `Research-Papers`) y comprobada contra el fragmento; la página es la del PDF. **[I]** = interpretación propia; **[H]** = hipótesis para el proyecto. Celdas "—" = aún no extraído (no significa que el paper no lo tenga).

Generado 2026-11-22. Para ampliar: consulta `ragflow_retrieval` con `document_ids` del paper (ver `papers_registry.csv`).

## Por paper

### LNO — Latent Neural Operator (NeurIPS 2024) · doc `9a7bd0ad…`
- **Método [E]:** módulo Physics-Cross-Attention (PhCA) que codifica la secuencia de entrada en un espacio latente aprendible; el operador PDE se aprende en ese espacio con una pila de Transformers (p. 2).
- **Problemas [E]:** forward e inverse; inverso = inferir solución/parámetros a partir de observaciones parciales {(x,u(x)) | x ∈ Ω' ⊂ Ω} (p. 4).
- **Resultados [E]:** Tabla 1, error L2 relativo (×10⁻²): Darcy 0.49, NS2d 8.45, Airfoil 0.51, Elasticity 0.52, Plasticity 0.29, Pipe 0.26 (p. 7, verificado contra el PDF). Mejor en 4 de 6 benchmarks (p. 7). ~30 % menos parámetros y ~50 % menos memoria que Transolver (p. 8–9).
- **Limitaciones:** —

### Adcock & Huang — How many measurements are enough? (NeurIPS 2025) · doc `3c46adae…`
- **Método [E]:** recuperación bayesiana por muestreo posterior con prior aproximado P; problema lineal y = Ax + e (p. 1–2). Teorema 1.1 (resultado principal simplificado) (p. 2).
- **Ecuaciones/resultados [E]:** para priors con dimensión latente k, el número de medidas m escala casi óptimamente como O(k log k) (p. 3). Extiende resultados de compressed sensing al caso bayesiano (p. 3–4).
- **Limitaciones [E]:** el teorema general (Teorema 3.1) solo se aplica a algunos casos: pushforwards Lipschitz, matrices gaussianas, transformadas ortogonales submuestreadas (p. 10). Propone como trabajo futuro el muestreo no uniforme basado en coherencias locales (p. 10–11).
- ⚠️ La extracción de fórmulas pierde subíndices/superíndices: verificar ecuaciones en el PDF.

### DINOZAUR — Light-Weight Diffusion Multiplier & UQ for FNO (NeurIPS 2025) · doc `5acbeee9…`
- **Método [E]:** FNO con multiplicador de difusión ligero; variante bayesiana para UQ ("Bayesian DINOZAUR") (p. 9). Código: github.com/PhysicsXLtd/DINOZAUR; datos públicos (p. 16).
- **Resultados [E]:** DINOZAUR_B iguala o supera a los baselines (dropout, Laplace) con menor NLL; métricas con Uncertainty Toolbox (p. 9).
- **Limitaciones [E]:** la variante con gradientes es lenta, limitada por el coste de la FFT (p. 9–10).

### PhySense (NeurIPS 2025) · doc `11fe26e2…`
- **Método [E]:** marco de dos etapas: reconstrucción de campos densos a partir de observaciones dispersas + optimización de la ubicación de sensores (p. 1). La ubicación se optimiza por gradiente proyectado sobre el dominio factible D (p. 5).
- **Baselines [E]:** SSPOR (PySensors, base POD/SVD) (p. 25–26).
- **Limitaciones [E]:** asume observaciones puntuales; sensores reales que integran una región no quedan modelados (p. 29).

### Verardo et al. — Reducing the number of leads for ECGI with GNN (STACOM 2024) · doc `d55c4aa1…`
- **Método [E]:** "lead-gating" con GNN sobre un espacio latente FMM; adyacencia entre electrodos por kernel RBF de sus posiciones; los pesos wᵢ permiten descartar derivaciones redundantes (p. 7). Baseline: Tikhonov de orden cero (p. 3).
- **Datos [E]:** datos simulados (modelo Eikonal) de 7 pacientes, 5 de entrenamiento y 2 de test, disponibles bajo petición (p. 7–8).
- **Métricas [E]:** MAE del mapa de activación y error de predicción del onset (p. 7).
- **Resultados [E]:** misma pérdida que el baseline con ~140 derivaciones eliminadas (p. 8); hasta 150 eliminadas sin afectar al error de onset con un solo onset (p. 9); la conclusión habla de reducir "by 50" con ligero aumento del error (p. 11).
- **[I]** Las cifras 50 / ~140 / 150 se refieren a métricas y escenarios distintos; confirmar en Figuras 2–3 antes de citarlas.

### Revisión sistemática ECGI (Mayorca-Torres et al.) · doc `5890af53…`
- **Método [E]:** revisión sistemática; búsqueda en Scopus y WoS el 15-ene-2024, estudios 2010–2023 revisados por pares en inglés (p. 1, 5–6).
- **Datos [E]:** recoge configuraciones experimentales; entre ellas, ex vivo torso-tank de la Universidad de Utah (p. 11) — el mismo origen que `Dataset/Utah-10-03-02` y el pipeline Utah-2002.
- Año de publicación y DOI: no constan en el PDF.

### Tesis (Daza Renza & Holguín Torres, U. Mariana, 2024) · doc `c76a7b8e…`
- **Tema [E]:** reconstrucción ECGI con aprendizaje automático (p. 1); matriz de artículos relacionados (Tabla 1, p. 28–30).
- **Resultados [E]:** el modelo reconstruye la señal ECGI; tiempo de respuesta 30 min 1 s (p. 47–48).
- **Recomendaciones [E]:** buscar nuevos datasets de ECGI para evaluar la capacidad de generalización (p. 50).

## Transversal

| Eje | Papers | Nota |
|---|---|---|
| Cuántas / qué medidas | Adcock (teoría), PhySense (optimización de sensores), STACOM (reducción de derivaciones ECGI) | [I] los tres abordan la afirmación 1 de la propuesta ("menos mediciones") desde ángulos distintos: cota teórica, optimización y poda aprendida. |
| Operadores neuronales | LNO, DINOZAUR | [I] LNO admite observaciones parciales y desacopladas; DINOZAUR aporta UQ para FNO. |
| Incertidumbre | DINOZAUR (UQ bayesiana), Adcock (muestreo posterior) | [I] base para la afirmación 3 ("incertidumbre confiable"). |
| Robustez a fallos de sensores | STACOM (eliminación progresiva de derivaciones) | [I] único con un experimento cercano a la afirmación 2; ninguno evalúa fallos aleatorios de sensores — **[H]** hueco a cubrir. |
| ECGI / datos Utah | Revisión, tesis, STACOM | [E] Utah torso-tank citado en la revisión (p. 11). |

**[H]** Combinar la selección de sensores por gradiente de PhySense con la UQ de DINOZAUR sobre un operador tipo LNO, en geometría Utah torso-tank, encaja con la propuesta. Es una hipótesis de diseño, no un resultado de ningún paper.

## Propuesta derivada
Propuesta completa de selección de electrodos + UQ sobre Utah-10-03-02 (síntesis de los 7 papers, datos verificados, experimentos): `research/propuesta_seleccion_electrodos.html`.

## Literatura externa sobre selección de electrodos
Búsqueda sistemática del 2026-12-03 (trabajos cercanos, robustez, metodología y huecos): `docs/estado_arte_seleccion_electrodos.md`. [I] El más cercano es Gharbalchi No et al. 2020 (192 → 64/32 electrodos); no encontré NSGA-II en ECGI de potenciales. Pendiente leer textos completos.
