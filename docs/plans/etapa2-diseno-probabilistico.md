# Etapa 2 (propuesta, sin entrenamiento): baseline gaussiano y Deep Ensembles con máscaras de electrodos

> Diseño para aprobación. No entrenar nada hasta aprobar este documento.

## Objetivo

Estimar el potencial epicárdico x ∈ R^599 a partir del torso y ∈ R^192 con incertidumbre calibrada, usando los mismos subconjuntos de electrodos seleccionados en la etapa 1 y el mismo protocolo LOGO de cuatro grupos.

## Fuentes de la literatura

- Papers indexados en RAGFlow (`Research-Papers`):
  - **DINOZAUR (NeurIPS 2025, p. 3):** indica que los ensembles son un método general de UQ que "typically require extra computations or careful calibration". Sostiene que no hay UQ dentro de los operadores neurales. *Interpretación:* motiva comparar un ensemble con un baseline probabilístico explícito.
  - **PhySense (NeurIPS 2025, p. 7):** entrena con 10–100 sensores seleccionados al azar y da el mapa de tierra como entrada adicional. *Evidencia:* la máscara o la geometría se tratan como entrada, no como parte de la arquitectura.
  - **PhySense (p. 2):** los métodos deterministas (VoronoiCNN, Senseiver) no caracterizan incertidumbre. *Evidencia.*
- **Deep Ensembles (Lakshminarayanan et al., 2017):** no está en el corpus indexado. Su descripción aquí es conocimiento externo **no verificado en las fuentes del proyecto**. Hay que leerlo y comprobarlo antes de citarlo.

## Entradas, salidas y geometría

- **Entrada por muestra:**
  - `y_m = m ⊙ y` ∈ R^192: mediciones del torso, con ceros en los electrodos no seleccionados.
  - `m` ∈ {0, 1}^192: máscara de electrodos seleccionados.
  - `c` ∈ R^{192×3}: coordenadas de los electrodos (`tank_192.pts`), normalizadas con estadísticas del grupo de entrenamiento.
- **Salida:** μ(y, m) ∈ R^599 y log-varianza ℓ(y, m) ∈ R^599.
- **Tratamiento de máscara:** tamaño de entrada fijo (192) para que una sola arquitectura sirva para todos los K. Los electrodos enmascarados no deben influir en la salida (prueba de gradiente nulo).

## Arquitectura propuesta (una por miembro del ensemble)

1. Token por electrodo: `[y_i·m_i, m_i, c_i]` ∈ R^5.
2. Codificador por electrodo: MLP compartido (5 → 64 → 64).
3. Agregación invariante: suma ponderada por la máscara, normalizada por K, para que el resultado no dependa del orden.
4. Decodificador: MLP (64 → 256 → 256 → 1198), que produce μ y ℓ para los 599 nodos.

Tamaño objetivo: menos de 1e6 parámetros. Datos: alrededor de 15 000 frames de torso en total, correlacionados dentro de cada run; por eso el número de parámetros se mantiene pequeño.

## Función de pérdida

Gaussiana heteroscedástica por nodo:

`L = mean_j [ ℓ_j/2 + (x_j − μ_j)² / (2·exp(ℓ_j)) ]`

con ℓ acotada, por ejemplo `ℓ = clamp(ℓ, −10, 10)`, para evitar varianzas degeneradas. Todos los datos se normalizan con media y desviación del grupo de entrenamiento.

## Separación de datos

- **Externa (LOGO, 4 pliegues):** el grupo de prueba no se usa en ningún paso de entrenamiento, selección de hiperparámetros ni parada temprana.
- **Interna:** dentro del entrenamiento externo, LOGO sobre los 3 grupos restantes. La validación interna decide:
  - número de épocas (parada temprana sobre la pérdida de validación interna);
  - anchura de capas, tasa de aprendizaje y decaimiento de pesos, elegidos en una rejilla pequeña fija.
- **Máscaras durante el entrenamiento:** máscaras aleatorias de tamaño K ∈ {16, 32, 64, 96, 192}, muestreadas de los 192 electrodos con semillas fijas. Las máscaras de selección (método × K) se usan solo para evaluación en prueba.
- **Control de duplicados:** igual que en la etapa 1 (sin duplicados exactos; correlación cruzada registrada).

## Incertidumbre

- **Ensemble:** M = 5 miembros con semillas distintas.
- **Media:** μ̄ = (1/M) Σ μ_m.
- **Varianza total:** σ²_tot = (1/M) Σ (σ²_m + μ_m²) − μ̄². Se descompone en:
  - aleatoria (aleatoric): (1/M) Σ σ²_m;
  - epistémica: (1/M) Σ (μ_m − μ̄)².

## Baseline probabilístico gaussiano

Modelo lineal gaussiano sobre la misma máscara S:

- Prior: x ~ N(μ_x, Σ_x), con μ_x y Σ_x estimados solo con los grupos de entrenamiento del pliegue (Σ_x puede regularizarse con un término diagonal fijado por validación interna).
- Verosimilitud: y_S = A_S x + ε, con ε ~ N(0, σ²I). σ² se estima con validación interna.
- Posterior: media μ_post = μ_x + Σ_x A_Sᵀ (A_S Σ_x A_Sᵀ + σ²I)⁻¹ (y_S − A_S μ_x); covarianza Σ_post = Σ_x − Σ_x A_Sᵀ (A_S Σ_x A_Sᵀ + σ²I)⁻¹ A_S Σ_x.

Propiedad comprobable: si Σ_x = τ²I y μ_x = 0, la media posterior es la solución de Tikhonov con λ = σ²/τ². Es una prueba unitaria de la implementación.

Implementación numérica: usar factorización de Cholesky o SVD de A_S Σ_x^{1/2}, no inversas explícitas.

## Métricas

Precisión (igual que la etapa 1): RMSE, CC, RE.

Calibración y cobertura (sobre prueba, por run y agregadas):

- **NLL gaussiano medio** por nodo.
- **Cobertura nominal:** fracción de nodos con |x − μ| ≤ z·σ, para z con cobertura nominal 50 %, 90 % y 95 %.
- **Histograma PIT** y su distancia a uniforme (estadístico KS).
- **Nitidez (sharpness):** media de σ.
- **Calibración por run:** cobertura por run para detectar variación entre intervenciones.

## Comparación justa

- Misma partición LOGO, mismos grupos de entrenamiento y prueba, mismas máscaras de evaluación (método × K × semilla).
- Mismo presupuesto de entrenamiento para el ensemble (épocas fijas por validación interna, no por K).
- El baseline gaussiano y Tikhonov usan exactamente las mismas máscaras y los mismos datos de entrenamiento para estimar parámetros.
- Métricas idénticas.

## Pruebas planeadas

1. Electrodos enmascarados no afectan la salida (gradiente nulo respecto a y_i cuando m_i = 0).
2. Invariancia a la permutación de electrodos (con la misma máscara).
3. Pérdida gaussiana igual a la referencia en un caso sintético.
4. Cobertura nominal en datos sintéticos gaussianos correctos: 50/90/95 % dentro de tolerancia.
5. Baseline gaussiano reduce a Tikhonov en el caso Σ_x = τ²I.
6. Sin fuga: el grupo de prueba no aparece en ningún conjunto de entrenamiento ni validación.

## Riesgos y limitaciones

- Cuatro grupos del mismo animal: la calibración por grupo tendrá muy pocos casos.
- La varianza epistémica con M = 5 es una estimación gruesa.
- El error de la matriz A (aprox. 11 % frente a la BEM independiente) no entra en la incertidumbre; la cobertura será optimista respecto a la incertidumbre real del modelo.
- Los frames de un mismo run están correlacionados; el número efectivo de muestras es menor que el de frames.

## Preguntas abiertas para aprobación

1. ¿Aceptas un MLP con agregación por máscara como arquitectura inicial, o prefieres un operador neural (LNO) como en el paper de NeurIPS 2024? El LNO requeriría diseñar la codificación de geometría con más cuidado.
2. ¿Entrenamos con máscaras aleatorias de K variable (un modelo para todos los K) o un modelo por K?
3. ¿Confirmas M = 5 miembros y la pérdida gaussiana?
