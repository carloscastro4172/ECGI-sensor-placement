"""Selectores de electrodos del torso (universo de 192 electrodos).

Interfaz común:
  - A: matriz de transferencia (n_sensores x n_epicardio), n_sensores = 192.
  - D: distancias geodésicas entre electrodos (n_sensores x n_sensores).
  - K: número de electrodos a elegir, 1 <= K <= n_sensores.
  - seed: semilla (solo el aleatorio la usa).
  - Devuelven índices enteros únicos, ordenados ascendentemente, de longitud K.

Ningún selector recibe señales ni etiquetas de grupo: la selección no depende
de los datos de entrenamiento, validación ni prueba.

Reglas de desempate: en todos los argmax se toma el índice más pequeño.
"""
import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra


def _validar(n, K):
    if not (1 <= K <= n):
        raise ValueError(f'K debe estar en [1, {n}]')


def distancias_geodesicas(vertices, faces, indices):
    """Distancia geodésica (aristas de la malla) entre los nodos `indices`.

    vertices: (N, 3); faces: (M, 3) 0-based; indices: nodos de los electrodos.
    """
    vertices = np.asarray(vertices, float)
    faces = np.asarray(faces, int)
    indices = np.asarray(indices, int)
    n = len(vertices)
    aristas = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    aristas = np.unique(np.sort(aristas, axis=1), axis=0)  # cada arista una vez (dos caras la comparten)
    peso = np.linalg.norm(vertices[aristas[:, 0]] - vertices[aristas[:, 1]], axis=1)
    G = coo_matrix((np.r_[peso, peso], (np.r_[aristas[:, 0], aristas[:, 1]], np.r_[aristas[:, 1], aristas[:, 0]])),
                   shape=(n, n)).tocsr()
    D = dijkstra(G, directed=False, indices=indices)[:, indices]
    if not np.isfinite(D).all():
        raise ValueError('la malla no es conexa entre los electrodos')
    return D


def aleatorio(A, K, D=None, seed=0, **_):
    _validar(A.shape[0], K)
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(A.shape[0], size=K, replace=False))


def _centros_farthest_point(D, K):
    """k-centros voraz: medoide global, luego el punto más lejano a los centros ya elegidos.

    Devuelve los centros en orden de elección.
    """
    n = D.shape[0]
    c = [int(np.argmin(D.sum(axis=1)))]
    dmin = D[c[0]].copy()
    while len(c) < K:
        candidato = np.where(np.isin(np.arange(n), c), -np.inf, dmin)
        siguiente = int(np.argmax(candidato))
        c.append(siguiente)
        dmin = np.minimum(dmin, D[siguiente])
    return c


def voronoi(A, K, D, seed=None, **_):
    """Centros k-centros: cobertura geométrica sin datos ni matriz de transferencia."""
    _validar(np.shape(D)[0], K)
    return np.sort(_centros_farthest_point(np.asarray(D, float), K))


def asignacion_voronoi(D, K):
    """Celdas de Voronoi geodésicas: centros en orden de elección y dueño de cada electrodo.

    Devuelve (centros, dueno): centros es la lista c_1..c_K (orden de elección) y
    dueno[i] = t indica que el electrodo i pertenece a la celda de centros[t].
    Desempate: centro elegido antes (np.argmin toma el primer mínimo).
    """
    D = np.asarray(D, float)
    _validar(D.shape[0], K)
    centros = _centros_farthest_point(D, K)
    dueno = np.argmin(D[:, centros], axis=1)
    return centros, dueno


def _ganancias_dopt(M, A_candidatos):
    """log(1 + a^T M^{-1} a) para cada fila, usando Cholesky (sin inversa explícita)."""
    L = cholesky(M, lower=True)
    W = solve_triangular(L, A_candidatos.T, lower=True)
    return np.log1p(np.sum(W * W, axis=0))


def dopt_greedy_detalle(A, K, lambda0=1.0):
    """Orden de elección y ganancias de cada paso (para verificación)."""
    A = np.asarray(A, float)
    n, m = A.shape
    _validar(n, K)
    if lambda0 <= 0:
        raise ValueError('lambda0 debe ser positivo')
    M = lambda0 * np.eye(m)
    elegidos, ganancias = [], []
    for _ in range(K):
        g = _ganancias_dopt(M, A)
        g[elegidos] = -np.inf
        i = int(np.argmax(g))
        elegidos.append(i)
        ganancias.append(float(g[i]))
        M = M + np.outer(A[i], A[i])
    return np.array(elegidos), np.array(ganancias)


def dopt_greedy(A, K, D=None, seed=None, lambda0=1.0, **_):
    """D-optimalidad voraz: maximiza log det(lambda0 I + A_S^T A_S) añadiendo un electrodo por paso.

    lambda0 es el prior de precisión del criterio; es distinto del λ de Tikhonov y se fija a priori.
    Devuelve los índices ordenados; el orden de elección está en dopt_greedy_detalle.
    """
    orden, _ = dopt_greedy_detalle(A, K, lambda0=lambda0)
    return np.sort(orden)


def dopt_greedy_referencia(A, K, lambda0=1.0):
    """Implementación de referencia lenta: determinantes por fuerza bruta. Solo para pruebas."""
    A = np.asarray(A, float)
    n, m = A.shape
    _validar(n, K)
    elegidos = []
    for _ in range(K):
        M = lambda0 * np.eye(m) + sum((np.outer(A[i], A[i]) for i in elegidos), np.zeros((m, m)))
        sign0, ld0 = np.linalg.slogdet(M)
        mejor, mejor_g = None, -np.inf
        for i in range(n):
            if i in elegidos:
                continue
            s, ld = np.linalg.slogdet(M + np.outer(A[i], A[i]))
            g = ld - ld0
            if g > mejor_g:
                mejor, mejor_g = i, g
        elegidos.append(mejor)
    return np.sort(np.array(elegidos))


def hibrido(A, K, D, seed=None, lambda0=1.0, **_):
    """Voronoi + D-optimalidad dentro de cada celda.

    1. Centros k-centros en orden de elección c_1..c_K (cobertura geométrica).
    2. Cada electrodo se asigna al centro más cercano en D (desempate: centro elegido antes).
       La celda de c_t siempre contiene a c_t, así que ninguna es vacía.
    3. Para t = 1..K, en orden: elegir de la celda de c_t el electrodo con mayor ganancia
       log(1 + a^T M^{-1} a), donde M incluye los electrodos ya elegidos en celdas anteriores.
       Desempate: índice más pequeño.
    Resultado: exactamente un electrodo por celda, ganancias actualizadas con la selección previa.
    """
    A = np.asarray(A, float)
    D = np.asarray(D, float)
    n, m = A.shape
    _validar(n, K)
    if lambda0 <= 0:
        raise ValueError('lambda0 debe ser positivo')
    centros, dueno = asignacion_voronoi(D, K)
    sub = D[np.ix_(centros, centros)] + np.where(np.eye(K, dtype=bool), np.inf, 0.0)
    if np.any(sub == 0):
        raise ValueError('centros duplicados (distancia cero entre electrodos distintos)')
    M = lambda0 * np.eye(m)
    elegidos = []
    for t, c in enumerate(centros):
        celda = np.where(dueno == t)[0]
        g = _ganancias_dopt(M, A[celda])
        i = int(celda[int(np.argmax(g))])
        elegidos.append(i)
        M = M + np.outer(A[i], A[i])
    return np.sort(np.array(elegidos))


SELECTORES = {'aleatorio': aleatorio, 'voronoi': voronoi, 'dopt': dopt_greedy, 'hibrido': hibrido}


def seleccionar(nombre, A, K, D, seed=None, lambda0=1.0):
    if nombre not in SELECTORES:
        raise ValueError(f'selector desconocido: {nombre}')
    return SELECTORES[nombre](A, K, D=D, seed=seed, lambda0=lambda0)
