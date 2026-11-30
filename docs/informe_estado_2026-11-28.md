# Informe de estado: 28-11-2026

Leyenda: 🟥 rojo = bloquea o contradice lo que asumíamos, revisar antes de avanzar. 🟨 amarillo = incierto o pendiente de comprobar. 🟦 azul = verificado con evidencia, o decisión tomada.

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

## 6. Próximos pasos (ordenados)

1. 🟥 Investigar la correspondencia de 10-03-02: probar las convenciones de orden y referencia que sí funcionan en Utah-2002, y decidir si pasamos a la opción 2 (matriz de transferencia aprendida por sesión) si no hay solución en un tiempo corto.
2. 🟥 Reescribir F1–F3 con las definiciones aprobadas (U(S) del ensemble, G(S) geométrico y su combinación).
3. 🟥 Resolver las etiquetas de `Runs.pdf` y agrupar por sesión antes de particionar.
4. 🟨 Cerrar la bibliografía: resultado de la tarea Codex y lectura de Deep Ensembles.
5. 🟨 Confirmar unidades con el autor del dataset o con la documentación del experimento.
6. 🟦 Protocolo experimental: solo documento, sin ejecutar nada hasta tu aprobación explícita.
