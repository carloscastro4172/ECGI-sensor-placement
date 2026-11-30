"""Protocolo de evaluación de selección de electrodos sobre Utah-2002 (leave-one-group-out anidado).

Garantías de no fuga:
  - Los selectores solo reciben A (192x599) y D (192x192). No reciben señales ni grupos.
  - λ de Tikhonov se elige solo con grupos de entrenamiento externos del pliegue.
    El grupo de prueba no participa en ninguna elección.
  - λ0 del criterio D-óptimo se fija con una regla sobre A (energía media de sensor),
    no se ajusta con datos.
  - Las pérdidas de electrodos usan λ de Tikhonov ya fijado y patrones de pérdida
    que dependen solo de A y de semillas fijas.
"""
import time
from pathlib import Path

import numpy as np
import scipy.io as sio
from scipy.spatial import cKDTree

from . import seleccion_electrodos as se
from .utah2002_io import load_bem, load_geometria
from .utah2002_particiones import pliegues
from .utah2002_runs import RUNS, load_run
from .utah2002_tikhonov import _factor, _reconstruir, metricas

LAMBDAS = np.logspace(-10, 1, 67)
METODOS = ('aleatorio', 'voronoi', 'dopt', 'hibrido')


def geometria_electrodos(root):
    """A (192x599), D geodésica entre los 192 electrodos sobre tank_771_closed, índices en la malla."""
    root = Path(root)
    tank = sio.loadmat(root / 'Meshes/tank_771_closed.mat', squeeze_me=True, struct_as_record=False)['torso']
    V = np.asarray(tank.node, float).T
    F = np.asarray(tank.face, int).T - 1
    pts = np.asarray(load_geometria(root)['tank_192']['pts'], float).T
    dist, idx = cKDTree(V).query(pts)
    if dist.max() != 0 or len(np.unique(idx)) != len(pts):
        raise ValueError('los electrodos del tanque no coinciden exactamente con nodos de la malla cerrada')
    A = load_bem(root)
    D = se.distancias_geodesicas(V, F, idx)
    lambda0 = float(np.sum(A * A) / A.shape[0])  # energía media por sensor: escala fija, no ajustada
    return {'A': A, 'D': D, 'idx': idx, 'lambda0': lambda0}


def datos_grupo(root, grupo):
    """Concatena los runs de un grupo: Y (192 x frames), X (599 x frames)."""
    Y, X = [], []
    for run in RUNS[grupo]:
        d = load_run(root, grupo, run)
        y, x = np.asarray(d['torso'], float), np.asarray(d['cage'], float)
        if not (np.isfinite(y).all() and np.isfinite(x).all()):
            raise ValueError(f'datos no finitos en {grupo}/{run}')
        Y.append(y)
        X.append(x)
    return np.concatenate(Y, axis=1), np.concatenate(X, axis=1)


def seleccion(geo, metodo, K, seed):
    """Índices de electrodos. No depende de grupos ni de señales."""
    t0 = time.perf_counter()
    S = (np.arange(K) if K == geo['A'].shape[0] else
         se.seleccionar(metodo, geo['A'], K, geo['D'], seed=seed, lambda0=geo['lambda0']))
    return S, time.perf_counter() - t0


def _perdida_aleatoria(S, p, seed=12345):
    k = int(round(p * len(S)))
    rng = np.random.default_rng(seed)
    quitar = rng.choice(len(S), size=k, replace=False)
    return np.setdiff1d(S, S[quitar])


def _perdida_informativa(A, S, p, lambda0):
    """Quita los electrodos de S con mayor apalancamiento ridge dentro de S (solo depende de A)."""
    AS = A[S]
    M = AS.T @ AS + lambda0 * np.eye(A.shape[1])
    h = np.einsum('ij,ij->i', AS, np.linalg.solve(M, AS.T).T)
    k = int(round(p * len(S)))
    quitar = np.argsort(-h, kind='stable')[:k]
    return np.setdiff1d(S, S[quitar])


def elegir_lambda_grupos(factor, datos, grupos_entrenamiento, S, malla):
    errores = np.zeros((len(grupos_entrenamiento), len(malla)))
    for i, grupo in enumerate(grupos_entrenamiento):
        Y, X = datos[grupo]
        u, _, _ = factor
        proyeccion = u.T @ Y[S]
        norma = np.linalg.norm(X)
        for j, lam in enumerate(malla):
            xhat = _reconstruir(factor, None, lam, proyeccion=proyeccion)
            errores[i, j] = np.linalg.norm(xhat - X) / norma
    return float(malla[np.argmin(errores.mean(axis=0))])


def elegir_malla_global(configuraciones):
    malla = LAMBDAS
    lambdas = [elegir_lambda_grupos(*config, malla) for config in configuraciones]
    borde = sum(lam == malla[0] for lam in lambdas)
    return lambdas, malla, borde


def evaluar_pliegue(geo, datos, metodo, K, seed, prueba, grupos_entrenamiento, S=None, tiempo_sel=None,
                    perdidas=(0.1, 0.2), lam=None, factor=None, runs_prueba=None):
    """Un pliegue externo para (metodo, K, seed).

    datos: dict grupo -> (Y, X). Solo los grupos de entrenamiento externos se usan para λ.
    """
    if prueba in grupos_entrenamiento:
        raise ValueError('el grupo de prueba no puede estar en entrenamiento')
    A, D = geo['A'], geo['D']
    if S is None:
        S, tiempo_sel = seleccion(geo, metodo, K, seed)
    A_S = A[S]
    t0 = time.perf_counter()
    if factor is None:
        factor = _factor(A_S)
        t_factor = time.perf_counter() - t0
    else:
        t_factor = None

    if lam is None:
        lam = elegir_lambda_grupos(factor, datos, grupos_entrenamiento, S, LAMBDAS)

    def evaluar_con(Sx, factor_x):
        Yp, Xp = datos[prueba]
        t1 = time.perf_counter()
        xhat = _reconstruir(factor_x, Yp[Sx], lam)
        t_rec = time.perf_counter() - t1
        m = metricas(xhat, Xp)
        resultado = {'rmse': m['rmse'], 'cc': m['cc'], 're': m['re'], 'n_sensores': int(len(Sx)), 't_rec': t_rec}
        if runs_prueba is not None:
            resultado['por_run'] = []
            inicio = 0
            for run, n_frames in runs_prueba:
                fin = inicio + n_frames
                resultado['por_run'].append({'run': run, **metricas(xhat[:, inicio:fin], Xp[:, inicio:fin]),
                                             'n_frames': n_frames})
                inicio = fin
            if inicio != Xp.shape[1]:
                raise ValueError('los frames de los runs no coinciden con el grupo')
        return resultado

    principal = evaluar_con(S, factor)
    principal.update({'lambda': lam, 't_sel': tiempo_sel, 't_factor': t_factor})
    resultado = {'metodo': metodo, 'K': int(K), 'seed': int(seed), 'prueba': prueba, 'principal': principal,
                 'perdida_aleatoria': {}, 'perdida_informativa': {}}
    for p in perdidas:
        Sr = _perdida_aleatoria(S, p)
        resultado['perdida_aleatoria'][p] = evaluar_con(Sr, _factor(A[Sr]))
        Si = _perdida_informativa(A, S, p, geo['lambda0'])
        resultado['perdida_informativa'][p] = evaluar_con(Si, _factor(A[Si]))
    return resultado


def cargar_datos(root, grupos):
    return {g: datos_grupo(root, g) for g in grupos}


def piloto(root, manifiesto, metodos=METODOS, Ks=(16, 32), seeds_aleatorio=(0, 1, 2), geo=None, datos=None):
    """Experimento piloto: todos los pliegues, pocos K y semillas."""
    geo = geo or geometria_electrodos(root)
    grupos = manifiesto['grupos']
    datos = datos or cargar_datos(root, grupos)
    salida = []
    for prueba, info in pliegues(grupos).items():
        entrenamiento = info['entrenamiento']
        for metodo in metodos:
            semillas = seeds_aleatorio if metodo == 'aleatorio' else (0,)
            for K in Ks:
                for seed in semillas:
                    salida.append(evaluar_pliegue(geo, datos, metodo, K, seed, prueba, entrenamiento))
    return salida
