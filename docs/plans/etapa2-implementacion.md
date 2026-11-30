# Etapa 2: implementación del modelo probabilístico (piloto de un fold, un miembro)

> Para Codex. Decisiones aprobadas en `docs/plans/etapa2-diseno-probabilistico.md` y en la aprobación del usuario. No cambiar arquitectura, pérdida ni métricas. No ejecutar el ensemble completo de 5 miembros ni los 4 folds. No modificar `Dataset/`, `Papers/` ni los JSON de `docs/resultados/`. No implementar BEM. No hacer commits.

**Goal:** implementar el MLP por electrodo con agregación por máscara y cantidad de sensores, la pérdida gaussiana heterocedástica, el baseline gaussiano con posterior analítica y las métricas; verificar con pruebas unitarias; ejecutar un piloto de un fold (test = I1), K=32, un miembro, y reportar memoria, tiempo, resultados y comprobaciones de fuga.

**Reutilizar:** `tools/utah2002_protocolo.py` (`geometria_electrodos`, `datos_grupo`, `seleccion`, `pliegues`), `tools/utah2002_particiones.py` (manifiesto), `tools/utah2002_tikhonov.py` (Tikhonov para la equivalencia), `tools/seleccion_electrodos.py`, `tools/correr_piloto2.py` (`cargar_runs`). No duplicar.

**Dependencia nueva:** PyTorch (CPU). Justificada por el MLP. Instalar solo en el entorno de ejecución (`uv run --with torch`), no añadir a ningún archivo de dependencias del proyecto. Registrar la versión usada.

## Entradas y salidas

- Muestra: frame t de un run.
- Por electrodo i en la máscara S: tokens `[ŷ_i, m_i, p_i, K/192]` donde:
  - `ŷ_i` = potencial del torso normalizado (media y desviación de entrenamiento),
  - `m_i` = 1 si i ∈ S,
  - `p_i` ∈ R³ = posición del electrodo normalizada con estadísticas de los 192 electrodos (constantes geométricas, no datos de prueba),
  - `K/192` = fracción de sensores disponibles, repetida en el token.
- Electrodos fuera de S: `ŷ_i = 0`, `m_i = 0`, pero `p_i` se mantiene para que el modelo tenga la geometría completa.
- Salida: μ ∈ R^599 y ℓ ∈ R^599 (log-varianza) sobre la normalización de x (media y desviación de entrenamiento).

## Arquitectura

1. Codificador por electrodo (compartido): MLP 6 → 64 → 64 con SiLU. Entrada de 6 dimensiones: `[ŷ_i, m_i, p_i (3), K/192]`.
2. Agregación invariante: suma ponderada por máscara, `h = Σ_i m_i·φ_i / max(K, 1)`, más `h_K = [h, K/192]`.
3. Decodificador: MLP 65 → 256 → 256 → 1198, salida dividida en μ y ℓ_raw.
4. Log-varianza acotada: `ℓ = 4·tanh(ℓ_raw/4)`.
5. Tamaño objetivo < 1e6 parámetros.

Semillas fijas por miembro. Gradientes: clip a norma 5. Parada: si aparece NaN o infinito, detener y registrar.

## Máscaras de entrenamiento

- En cada época, para cada frame de entrenamiento: K ~ uniforme sobre {16, 32, 64, 96, 192}, y S aleatorio de tamaño K sobre los 192 electrodos.
- Generador con semilla fija. Las máscaras de entrenamiento no dependen de grupos ni de datos de prueba.
- Las máscaras de evaluación son las de la etapa 1 (método × K × semilla), reutilizadas sin cambios.

## Normalización

- Media y desviación de ŷ y x calculadas solo sobre los grupos de entrenamiento del pliegue.
- Posiciones: constantes geométricas, sin dependencia de datos.
- Los parámetros de normalización se guardan en el resultado del pliegue.

## Pérdida

`L = mean_j [ ℓ_j/2 + (x̃_j − μ_j)² / (2·exp(ℓ_j)) ]`, con x̃ normalizada. Controles de estabilidad: detección de NaN, clip de gradiente, ℓ acotada.

## Separación de datos

- **Externa:** LOGO, 4 pliegues. Piloto: pliegue con prueba = I1.
- **Interna:** LOGO sobre los 3 grupos de entrenamiento. En el piloto se usa un único modelo; la validación interna decide la parada temprana (número de épocas) con una sola partición interna: validación = I2 (de entre Control, I2, I3), entrenamiento = Control + I3. Documentar la elección. Después, reentrenar con todos los grupos de entrenamiento externos usando el número de épocas elegido.
- El grupo de prueba no aparece en ningún paso.

## Baseline gaussiano

- Prior: x̃ ~ N(μ_x, Σ_x) con μ_x y Σ_x de los grupos de entrenamiento del pliegue, en normalización. Σ_x + δI con δ elegido en validación interna (rejilla fija).
- Verosimilitud: ŷ_S = A_S x̃ + ε, ε ~ N(0, σ²I) (sobre normalización de y; ver nota). σ² elegido en validación interna.
- Posterior (forma analítica):
  - `μ_post = μ_x + Σ_x A_Sᵀ (A_S Σ_x A_Sᵀ + σ²I)⁻¹ (ŷ_S − A_S μ_x)`
  - `Σ_post = Σ_x − Σ_x A_Sᵀ (A_S Σ_x A_Sᵀ + σ²I)⁻¹ A_S Σ_x`
- Implementación numérica: Cholesky de `A_S Σ_x A_Sᵀ + σ²I`, sin inversas explícitas. `diag(Σ_post)` da la varianza por nodo.
- Nota: A_S actúa sobre x sin normalizar. Hay que expresar A_S y las normalizaciones de forma consistente (documentar la transformación en el código).

## Equivalencia con Tikhonov (prueba unitaria)

Con μ_x = 0 y Σ_x = τ²I, `μ_post = (A_Sᵀ A_S + (σ²/τ²)I)⁻¹ A_Sᵀ ŷ_S` (Tikhonov con λ = σ²/τ²). Verificar numéricamente con SVD y con `reconstruir_normal`, con tolerancia acotada por condición.

## Incertidumbre del ensemble

Para M miembros (en el piloto, M = 1; el código debe soportar M = 5):

- μ̄ = (1/M) Σ μ_m
- aleatoria: σ²_al = (1/M) Σ exp(ℓ_m)
- dispersión entre miembros (epistémica estimada): σ²_ep = (1/M) Σ (μ_m − μ̄)²
- total: σ²_tot = σ²_al + σ²_ep

Reportar **aleatoria** y **dispersión entre miembros** por separado, nunca mezcladas. Con M = 1 la dispersión es 0 y debe reportarse como "no aplica".

## Métricas

Sobre el grupo de prueba, por run y agregadas:

- RMSE, CC, RE (funciones existentes en `tools/utah2002_tikhonov.py`).
- NLL gaussiano medio por nodo y frame (en la escala original).
- Cobertura nominal de intervalos |x − μ| ≤ z·σ_tot para cobertura 50 %, 90 % y 95 % (z de la normal estándar).
- PIT: valores F(x) bajo N(μ, σ²); distancia KS a uniforme.
- Nitidez: media de σ_tot.
- Calibración por run: cobertura al 90 % por run.

## Pruebas unitarias (obligatorias)

1. Electrodos con m_i = 0 no influyen en la salida: gradiente de la salida respecto a ŷ_i es cero.
2. Invariancia a la permutación de electrodos con la misma máscara.
3. Pérdida gaussiana igual a una referencia calculada a mano en un caso pequeño.
4. Cobertura nominal en datos sintéticos gaussianos correctos: 50/90/95 % dentro de tolerancia (muestra grande, semilla fija).
5. Baseline gaussiano con Σ_x = τ²I y μ_x = 0 coincide con Tikhonov (λ = σ²/τ²).
6. Normalización: estadísticas calculadas solo sobre entrenamiento (prueba: cambiar datos de prueba no cambia la media ni la desviación).
7. Máscaras de entrenamiento: independientes de grupos (no reciben datos).
8. Sin fuga: el grupo de prueba no aparece en entrenamiento ni en validación interna (reutilizar `test_runs_disjuntos_en_pliegues`).
9. Estabilidad: la pérdida no produce NaN con log-varianza acotada en un caso extremo.

## Piloto

- Pliegue: prueba = I1; entrenamiento = Control, I2, I3.
- Modelo: un miembro (semilla 0).
- Evaluación: K = 32, con las cuatro máscaras de selección (aleatorio semilla 0, voronoi, dopt, hibrido), más el baseline gaussiano con las mismas máscaras.
- Registrar: tiempo de entrenamiento (por época y total), memoria pico (`resource.getrusage` o `tracemalloc`), épocas elegidas, métricas por run, NLL, cobertura 50/90/95 %, PIT, nitidez.
- Salida: `docs/resultados/etapa2_piloto.json` y un log en `docs/resultados/etapa2_piloto.log`.

## Criterios de aceptación

- Todas las pruebas unitarias pasan, junto con las de las etapas 1 y 2 existentes.
- El piloto produce métricas completas para los cuatro métodos a K=32.
- Comprobación de fuga registrada en el JSON (prueba no en entrenamiento, validación ni normalización).
- Memoria y tiempo registrados.
- No hay cambios en `Dataset/` ni en los JSON de etapa 1.

## Riesgos

- PyTorch en CPU puede ser lento: si una época supera 30 s, detenerse y reportar.
- Con un solo grupo de validación interno, la parada temprana es ruidosa; documentarlo.
- La dispersión de un miembro no es incertidumbre epistémica.

## Formato del resultado (Codex)

ESTADO: COMPLETADO / PARCIAL / BLOQUEADO
ARCHIVOS: [creados o modificados]
PRUEBAS: [aprobadas, fallidas, omitidas]
PILOTO: [tiempo, memoria, métricas principales]
FUGA: [comprobaciones]
RIESGOS: [relevantes]
PENDIENTES: [no resueltos]
