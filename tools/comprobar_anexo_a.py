"""Comprueba numéricamente el contraejemplo de la Proposición A.6 (no submodularidad de la traza)."""
from fractions import Fraction as Fr
import numpy as np

L = np.diag([0.5, 1.0])
nu = 1.0
a = np.array([-2.0, 5.0])
b = np.array([1.0, 1.0])


def ganancia(vectores, x):
    P = L + sum(np.outer(v, v) for v in vectores) / nu**2
    C = np.linalg.inv(P)
    return np.linalg.norm(C @ x)**2 / (nu**2 + x @ C @ x), x @ C @ x


g0, q0 = ganancia([], a)
g1, q1 = ganancia([b], a)
print(f'ganancia de a sobre el vacío: {g0:.6f} = 41/34 = {float(Fr(41, 34)):.6f}; a^T C a = {q0:.6f} = 33')
print(f'ganancia de a tras añadir b:  {g1:.6f} = 137/108 = {float(Fr(137, 108)):.6f}; a^T C_b a = {q1:.6f} = 131/4 = {float(Fr(131, 4)):.6f}')
print('violación de submodularidad (ganancia tras b mayor que sobre el vacío):', bool(g1 > g0))
assert abs(q1 - 131 / 4) < 1e-12 and abs(g1 - 137 / 108) < 1e-12 and abs(g0 - 41 / 34) < 1e-12 and g1 > g0
print('OK')
