# Protocolo A: sensibilidad a la regularización (λ individual frente a λ común)

Estado: **registrado antes de observar resultados**. Extensión posterior al protocolo original (`docs/resultados/comparacion_protocolo.json`); no es un contraste confirmatorio preregistrado desde el inicio.

## Pregunta

¿Cambia la comparación entre selectores cuando se usa un único λ por pliegue, fijado solo con datos de entrenamiento, en lugar del λ elegido para cada selección?

## Datos y partición (sin cambios)

- Matriz de transferencia A (192 × 599), geometría y registros de Utah-2002-05-15.
- LOGO externo de cuatro grupos: Control, I1, I2, I3. En cada pliegue f, el grupo de prueba es f y el entrenamiento externo T_f son los otros tres.
- Presupuestos K ∈ {16, 32, 64}.
- Selectores: aleatorio (semillas 0–19, como en el protocolo original), voronoi, dopt, hibrido (GeoSel). Referencia: completo (K = 192).

## Dos estrategias de λ

**Individual (referencia, ya ejecutada).** Para cada selección S del método m, K, semilla y pliegue f, λ_ind(m, K, s, f) = argmin sobre la malla `lambda_malla` de la media por grupo del RE en T_f, usando `elegir_lambda_grupos` del protocolo original. Los valores se leen de `comparacion_completa.json`, campo `principal.lambda`.

**Común (nueva).** Para cada pliegue f:

    λ_com(f) = argmin_{λ ∈ lambda_malla}  (1/3) Σ_{g ∈ T_f}  RE_g(λ),

donde RE_g(λ) = ‖X̂_g(λ) − X_g‖_F / ‖X_g‖_F es el error relativo de Frobenius sobre la matriz completa del grupo g (todos sus instantes), con X̂_g reconstruida con el arreglo completo (K = 192) y λ. Es exactamente la regla de `tools/utah2002_protocolo.py::elegir_lambda_grupos` aplicada al arreglo completo. Solo se usan los grupos de T_f. El grupo de prueba f no interviene en ningún paso.

**Erratum (registrado antes de observar resultados de A).** La versión inicial de este protocolo definía RE_g como «RE medio por instante». Eso no coincide con la regla congelada del protocolo original; la definición correcta es la de Frobenius sobre el grupo, como arriba. La métrica de comparación (RE de Frobenius por grupo de prueba y CC mediana por instante) no cambia.

Se aplica λ_com(f) a todas las selecciones del pliegue f (todos los métodos, K y semillas).

## Métricas y diferencias

- RE y CC mediana espacial por instante en el grupo de prueba f.
- Por método, K y pliegue: media sobre semillas (solo aleatorio tiene varias semillas).
- Diferencia pareada por pliegue: ΔRE(m, K, f) = RE_com − RE_ind, y la misma diferencia para CC.
- Comparación clave: diferencia de RE entre GeoSel y Voronoi, y entre GeoSel y D-óptimo, con su signo en cada pliegue.

## Regla de decisión (predefinida, descriptiva)

Sensibilidad: la ordenación frente a Voronoi o D-óptimo cambia de signo en la media de los cuatro pliegues, o el cambio medio absoluto del RE de GeoSel es ≥ 0,01 en al menos 3 de 4 pliegues. Se reportan todas las magnitudes aunque no se cumpla la regla.

## Salidas

- `docs/resultados/revision/a_lambda_comun.json`: λ_com por pliegue, RE/CC por configuración, diferencias pareadas y decisión.
- Hash del commit de este protocolo registrado dentro del JSON de salida.

## Limitaciones

Un corazón; cuatro grupos no son sujetos independientes. λ_com depende de un único arreglo de referencia (completo). No se modifican la malla de λ ni la regularización de Tikhonov.
