import numpy as np
from tools.revision_a_lambda_comun import elegir_lambda_comun
from tools.utah2002_tikhonov import _factor, _reconstruir

MALLA = np.logspace(-4, 1, 11)


def objetivos(factor, Y, X, malla):
    """Dos funciones objetivo: Frobenius por grupo (protocolo) y media por instante (incorrecta)."""
    proyeccion = factor[0].T @ Y
    frob, inst = [], []
    for lam in malla:
        xh = _reconstruir(factor, None, lam, proyeccion=proyeccion)
        frob.append(np.linalg.norm(xh - X) / np.linalg.norm(X))
        inst.append(np.mean(np.linalg.norm(xh - X, axis=0) / np.linalg.norm(X, axis=0)))
    return np.array(frob), np.array(inst)


def ejemplo_que_distingue():
    """Primer caso (semilla 0) en que el argmin de Frobenius difiere del argmin por instante."""
    rng = np.random.default_rng(0)
    for _ in range(2000):
        A = rng.normal(size=(4, 3))
        X = rng.normal(size=(3, 5)) * rng.uniform(0.1, 10, size=5)[None, :]
        Y = A @ X + 0.3 * rng.normal(size=(4, 5))
        factor = _factor(A)
        f, i = objetivos(factor, Y, X, MALLA)
        if np.argmin(f) != np.argmin(i):
            return factor, Y, X
    raise AssertionError('no se encontró ejemplo discriminante')


def test_lambda_comun_no_usa_grupo_de_prueba():
    factor = _factor(np.eye(2))
    datos = {'a': (np.eye(2), np.eye(2)), 'b': (np.eye(2), np.eye(2)),
             'test': (np.eye(2), np.eye(2) * 100)}
    malla = np.array([0.01, 10.0])
    a = elegir_lambda_comun(factor, datos, ['a', 'b'], malla)
    datos['test'] = (np.eye(2) * 1000, np.zeros((2, 2)))
    assert elegir_lambda_comun(factor, datos, ['a', 'b'], malla) == a == 0.01


def test_lambda_comun_usa_frobenius_por_grupo_no_media_por_instante():
    factor, Y, X = ejemplo_que_distingue()
    f, i = objetivos(factor, Y, X, MALLA)
    esperado = float(MALLA[np.argmin(f)])
    distinto = float(MALLA[np.argmin(i)])
    obtenido = elegir_lambda_comun(factor, {'g': (Y, X)}, ['g'], MALLA)
    assert obtenido == esperado
    assert obtenido != distinto
