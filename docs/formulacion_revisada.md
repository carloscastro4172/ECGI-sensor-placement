# Formulación revisada

## Supuestos

Sea \(V=\{1,\ldots,192\}\), \(A\in\mathbb R^{192\times247}\), con fila \(a_i^T\), \(a_i\in\mathbb R^{247}\), y \(S\subseteq V\). Se supone \(x\) independiente de \(\varepsilon\), \(\Sigma_x\succ0\) y \(\sigma^2>0\). Entonces \(C_S=\Sigma_{post}(S)\succ0\), para el modelo y posterior del enunciado. La independencia posterior de los datos requiere parámetros y \(A\) fijos.

**Hipótesis de correspondencia:** la matriz de 192 × 247 corresponde a este experimento y a sus nodos del sock. El proyecto también documenta una matriz medida de 192 × 599 para Utah-2002 ([CLAUDE.md](../CLAUDE.md)); no son intercambiables sin verificar dataset, orden y registro geométrico.

Contraste: la consulta RAGFlow fue rechazada por la política de aprobación; alternativa autorizada: `pdftotext` de `Papers/`. **Evidencia:** Adcock y Huang, *How many measurements are enough?*, p. 1, usan \(y=Ax+e\); Verardo et al., *Reducing leads for ECGI*, p. 3, emplean Tikhonov; *PhySense*, p. 5, define A-optimalidad mediante traza de covarianza. Las identidades siguientes son derivaciones propias, no atribuidas a esas fuentes. Se aplicaron las tres skills locales `proof-writer`, `proof-checker` y `ecgi-math-auditor`; la revisión algebraica no es una certificación formal automatizada.

## Demostraciones (estado DEMOSTRADA / HIPÓTESIS / REFUTADA)

**1a y 3. DEMOSTRADA.** Para \(i\notin S\), sea \(C=C_S\), \(a=a_i\), \(d=\sigma^2+a^TCa>0\). (1) Por Sherman–Morrison, \(C_{S\cup\{i\}}=C-Caa^TC/d\); el denominador es positivo por los supuestos. (2) Por linealidad y ciclicidad de la traza, la reducción es
\[
\frac{\operatorname{tr}(Caa^TC)}d=\frac{a^TC^2a}d=\frac{\|Ca\|^2}d=\Delta_i(S).
\]
La simetría de \(C\) justifica la última igualdad. La ganancia es no negativa y **depende de \(S\)**. Para \(i\in S\), la ganancia de conjuntos es cero y esta fórmula no aplica.

**1b. DEMOSTRADA.** Con \(I_S=C_S^{-1}\), el lema del determinante da
\(\det I_{S\cup\{i\}}=\det I_S(1+\sigma^{-2}a_i^TC_Sa_i)\). Ambas matrices son definidas positivas; al tomar logaritmos, la ganancia es \(\log(1+\sigma^{-2}a_i^TC_Sa_i)\).

**2. DEMOSTRADA.** Para \(\lambda>0\), ridge minimiza \(\|y-Ax\|^2+\lambda\|x\|^2\). Su ajuste es \(\widehat y=Hy\),
\[
H=A(A^TA+\lambda I_{247})^{-1}A^T\in\mathbb R^{192\times192},\qquad H_{ii}=\rho_F(i).
\]
Por tanto es el apalancamiento ridge del ajuste en el espacio de observaciones, calculado con la matriz completa. \(a_i\) es columna de 247 componentes. La matriz que lleva \(y\) a \(\hat x\) es de 247 × 192. Otra normalización de la pérdida reescala \(\lambda\).

**4. DEMOSTRADA para log det.** Defina \(f(S)=\log\det I_S-\log\det I_\varnothing\). Si \(S\subseteq T\), entonces \(I_T\succeq I_S\), de donde \(C_T\preceq C_S\): al congruir por \(I_S^{-1/2}\), invertir los autovalores mayores o iguales que uno y volver a congruir se obtiene la desigualdad. Así \(a_i^TC_Ta_i\le a_i^TC_Sa_i\); por 1b y la monotonía de \(\log\), los incrementos son decrecientes. Además son no negativos, por lo que \(f\) es monótona y submodular.

**REFUTADA para traza en general.** Para \(g(S)=\operatorname{tr}C_\varnothing-\operatorname{tr}C_S\), el código da \(\Delta_a(\varnothing)=41/34<137/108=\Delta_a(\{b\})\). Ambas filas son candidatas, con prior y ruido positivos; falla el rendimiento decreciente. La traza sí decrece por 1a. **HIPÓTESIS:** la submodularidad podría valer bajo restricciones adicionales o para una instancia concreta; hay que demostrarlas o comprobar todas las desigualdades pertinentes. Una muestra numérica no demuestra la propiedad general. No se atribuye garantía Greedy a la traza; para log det cualquier garantía exige precisar presupuesto y restricciones.

**5. DEMOSTRADA dimensionalmente.** Si \(x\) e \(y\) son potenciales en voltios, \(A\) es adimensional; \(\varepsilon\) tiene voltios y \(\sigma^2,\Sigma_x,C_S\) tienen V². \(I_S\) tiene V⁻²; usar diferencias de log determinantes equivale al logaritmo de una razón adimensional. \(\lambda\) tiene unidades de \(A^TA\), aquí adimensionales. Mezclar mV y V sin conversión cambia \(A\), covarianzas y ruido; no se ha verificado la escala de los datos. El cociente \(\|Ca\|^2\) sobre \(d\) da V².

**6. PROPUESTA (adaptaciones).** Para \(|S|=K\), con \(\lambda>0\), pesos fijos \(\rho(i)=\rho_F(i)\), distancia geodésica \(d_g\) y celdas \(V_s=\{i:s\text{ es un centro más cercano}\}\), con desempate fijo:
\[
F_1(S)=\sum_{s\in S}\rho(s)\quad(\max),\qquad
F_2(S)=G(S)=\sum_{s\in S}\sum_{i\in V_s}\rho(i)d_g(i,s)^2\quad(\min),
\]
\[
F_3(S)=\operatorname{tr}\Sigma_x-\operatorname{tr}C_S\quad(\max).
\]
\(F_1\) adapta el apalancamiento ridge, \(F_2\) propone cobertura geodésica ponderada, y \(F_3\) adapta la reducción A-óptima. Su combinación y pesos son propuestas, no resultados de los artículos citados; no se presupone submodularidad ni garantía para Greedy. Definir distancias finitas y \(K\ge1\) para \(F_2\).

## Comprobaciones numéricas (código y resultado)

Ejecutado con `python -I` y NumPy, sin entrenamiento:

```python
import numpy as np
from itertools import product
rng=np.random.default_rng(42)
R=rng.normal(size=(3,3)); P=R@R.T+np.eye(3)
A=rng.normal(size=(4,3)); v=.7
C=lambda rows: np.linalg.inv(np.linalg.inv(P)+A[rows].T@A[rows]/v)
B=C([0,1]); D=C([0,1,2]); a=A[2]
t=np.trace(B)-np.trace(D); tf=a@B@B@a/(v+a@B@a)
l=np.linalg.slogdet(np.linalg.inv(D))[1]-np.linalg.slogdet(np.linalg.inv(B))[1]
lf=np.log1p(a@B@a/v)
print('trace:',t,tf,'error:',abs(t-tf))
print('logdet:',l,lf,'error:',abs(l-lf))
P=np.diag([2.,1.]); b=np.array([1.,1.])
Q=np.linalg.inv(np.linalg.inv(P)+np.outer(b,b))
d=lambda M,z: z@M@M@z/(1+z@M@z)
for z in product(range(-5,6),repeat=2):
 a=np.array(z,dtype=float)
 if d(Q,a)>d(P,a)+1e-8:
  print('counterexample: a=',z,'b=(1,1), delta_empty=',d(P,a),'delta_b=',d(Q,a)); break
```

```text
trace: 1.0524542397278138 1.0524542397278134 error: 4.440892098500626e-16
logdet: 1.4969988259576028 1.496998825957602 error: 8.881784197001252e-16
counterexample: a= (-2, 5) b=(1,1), delta_empty= 1.2058823529411764 delta_b= 1.2685185185185184
```

## Preguntas abiertas

¿Qué archivo y unidades verifican la matriz 192 × 247 y el registro sock-torso? ¿Cómo se estimarán \(\Sigma_x\), \(\sigma^2\), \(\lambda\) y las distancias geodésicas? ¿Qué restricciones de colocación y qué regla de combinación de objetivos se usarán? La submodularidad de traza y la calibración de incertidumbre para los datos reales requieren comprobación independiente.
