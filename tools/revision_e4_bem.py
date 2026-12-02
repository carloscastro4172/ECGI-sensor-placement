"""Verificación independiente de la transferencia por capas simples P1."""
import hashlib
import json
import os
import time
from pathlib import Path

os.environ.setdefault('NUMBA_CACHE_DIR', '/tmp/ecgi_numba')

import bempp_cl.api as bem
import numpy as np
from scipy.io import loadmat
from scipy.linalg import solve
from scipy.spatial import ConvexHull, cKDTree

from .correr_tikhonov_ponderado import malla_torso
from .utah2002_forward import correlacion_espacial
from .utah2002_io import load_bem, load_geometria
from .utah2002_runs import load_run


def icosphere(level):
    phi = (1 + np.sqrt(5)) / 2
    vertices = np.array([(a, b, c) for a, b, c in
                         [(0, s, t * phi) for s in (-1, 1) for t in (-1, 1)] +
                         [(s, t * phi, 0) for s in (-1, 1) for t in (-1, 1)] +
                         [(t * phi, 0, s) for s in (-1, 1) for t in (-1, 1)]], float)
    vertices /= np.linalg.norm(vertices, axis=1)[:, None]
    faces = ConvexHull(vertices).simplices.copy()
    inward = np.einsum('ij,ij->i', np.cross(vertices[faces[:, 1]] - vertices[faces[:, 0]],
                                             vertices[faces[:, 2]] - vertices[faces[:, 0]]),
                       vertices[faces[:, 0]]) < 0
    faces[inward] = faces[inward][:, [0, 2, 1]]
    for _ in range(level):
        verts = vertices.tolist()
        midpoints = {}
        def midpoint(a, b):
            key = tuple(sorted((a, b)))
            if key not in midpoints:
                p = vertices[a] + vertices[b]
                p /= np.linalg.norm(p)
                midpoints[key] = len(verts)
                verts.append(p.tolist())
            return midpoints[key]
        refined = []
        for a, b, c in faces:
            ab, bc, ca = midpoint(a, b), midpoint(b, c), midpoint(c, a)
            refined.extend(((a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)))
        vertices, faces = np.asarray(verts), np.asarray(refined)
    return vertices, faces


def grid(vertices, faces):
    volume = np.einsum('ij,ij->', vertices[faces[:, 0]],
                       np.cross(vertices[faces[:, 1]], vertices[faces[:, 2]]))
    if volume < 0:
        faces = faces[:, [0, 2, 1]]
    return bem.grid.Grid(np.asarray(vertices.T, dtype=np.float64), np.asarray(faces.T, dtype=np.uint32))


def transfer(inner, outer, values):
    """Traza de capa simple; en la cara interior del tanque el salto es +I/2."""
    si = bem.function_space(inner, 'P', 1)
    so = bem.function_space(outer, 'P', 1)
    lap = bem.operators.boundary.laplace
    identity = bem.operators.boundary.sparse.identity
    def dense(op):
        return op.weak_form().to_dense()
    print('  ensamblando S jaula-jaula', flush=True)
    sii = dense(lap.single_layer(si, si, si))
    print('  ensamblando S tanque-jaula', flush=True)
    sio = dense(lap.single_layer(so, si, si))
    print('  ensamblando derivada tanque-jaula', flush=True)
    koi = dense(lap.adjoint_double_layer(si, so, so))
    print('  ensamblando derivada tanque-tanque', flush=True)
    koo = dense(lap.adjoint_double_layer(so, so, so))
    mi = identity(si, si, si).weak_form().to_dense()
    mo = identity(so, so, so).weak_form().to_dense()
    system = np.block([[sii, sio], [koi, koo + 0.5 * mo]])
    rhs = np.vstack((mi @ values, np.zeros((so.global_dof_count, values.shape[1]))))
    print('  resolviendo sistema', flush=True)
    density = solve(system, rhs, assume_a='gen', check_finite=False)
    del system, sii, sio, koi, koo
    print('  ensamblando traza tanque', flush=True)
    soi = dense(lap.single_layer(si, so, so))
    soo = dense(lap.single_layer(so, so, so))
    trace = soi @ density[:si.global_dof_count] + soo @ density[si.global_dof_count:]
    return solve(mo, trace, assume_a='pos', check_finite=False)


def sphere_validation(level):
    vertices, faces = icosphere(level)
    values = np.column_stack((np.ones(len(vertices)), vertices[:, 2]))
    result = transfer(grid(vertices, faces), grid(2 * vertices, faces), values)
    exact_l1 = (2 + 4 / 4) / (1 + 4) * vertices[:, 2]
    return {'nodes': len(vertices), 'faces': len(faces),
            'error_l0': float(np.max(np.abs(result[:, 0] - 1))),
            'error_l1': float(np.linalg.norm(result[:, 1] - exact_l1) / np.linalg.norm(exact_l1))}


def electrode_indices(root):
    vertices, _ = malla_torso(root)
    points = np.asarray(load_geometria(root)['tank_192']['pts'], float).T
    distances, indices = cKDTree(vertices).query(points)
    if distances.max() != 0 or len(np.unique(indices)) != 192:
        raise ValueError('los electrodos no coinciden exactamente con los nodos del tanque')
    return indices, distances


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    started = time.perf_counter()
    root = Path(os.environ['UTAH2002_DIR'])
    output = Path('docs/resultados/revision/e4_bem.json')
    paths = {'script': Path(__file__), 'cage': root / 'Meshes/cage.mat',
             'tank': root / 'Meshes/tank_771_closed.mat',
             'medida': root / 'Forward_Transforms/BEM_forward_transformation_measured_surface.mat'}
    report = {'bempp_cl_version': bem.__version__, 'sha256': {k: sha(v) for k, v in paths.items()},
              'formulacion': 'capa simple P1 Galerkin, normales salientes, salto interior +I/2 + K\', sin normalización',
              'esferas': []}
    refs = [(5.2e-4, 1.8e-3), (1.5e-4, 4.2e-4), (4e-5, 9.9e-5)]
    for level, ref in zip((2, 3, 4), refs):
        print(f'Esfera nivel {level}', flush=True)
        result = sphere_validation(level)
        result['referencia'] = {'l0': ref[0], 'l1': ref[1]}
        result['pasa'] = all(r / 2 <= x <= 2 * r for x, r in zip((result['error_l0'], result['error_l1']), ref))
        report['esferas'].append(result)
        print(json.dumps(result), flush=True)
        if not result['pasa']:
            report.update(estado='detenido_validacion_esferas', tiempo_segundos=time.perf_counter() - started)
            output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
            return 1
    cage = loadmat(paths['cage'], squeeze_me=True, struct_as_record=False)['cage']
    vi, fi = np.asarray(cage.node, float).T, np.asarray(cage.face, int).T - 1
    vo, fo = malla_torso(root)
    indices, distances = electrode_indices(root)
    independent = transfer(grid(vi, fi), grid(vo, fo), np.eye(len(vi)))[indices]
    measured = load_bem(root)
    diff = independent - measured
    correlations = [np.corrcoef(a, b)[0, 1] for a, b in zip(independent, measured)]
    report['mallas'] = {'cage': {'nodos': len(vi), 'caras': len(fi)},
                        'tanque': {'nodos': len(vo), 'caras': len(fo)},
                        'electrodos': len(indices), 'distancia_maxima': float(distances.max())}
    report['metricas'] = {'frobenius_relativo': float(np.linalg.norm(diff) / np.linalg.norm(measured)),
                          'pearson_mediana_filas': float(np.median(correlations)),
                          'max_diferencia': float(np.max(np.abs(diff))),
                          'max_medida': float(np.max(np.abs(measured))),
                          'sumas_filas_medida': [float(measured.sum(axis=1).min()), float(measured.sum(axis=1).max())],
                          'sumas_filas_independiente': [float(independent.sum(axis=1).min()), float(independent.sum(axis=1).max())]}
    report['runs'] = {}
    for group, run in [('Control', 3), ('I1', 9), ('I2', 19), ('I3', 27)]:
        data = load_run(root, group, run)
        row = {}
        for name, matrix in [('medida', measured), ('independiente', independent)]:
            pred, y = matrix @ data['cage'], data['torso']
            valid = (np.std(y, axis=1) > 0) & (np.std(pred, axis=1) > 0)
            row[name] = correlacion_espacial(y[valid], pred[valid])
        report['runs'][f'{group}/{run}'] = row
    report.update(estado='completado', tiempo_segundos=time.perf_counter() - started)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
