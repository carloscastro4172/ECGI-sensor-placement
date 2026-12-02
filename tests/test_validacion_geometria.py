import json

import numpy as np

from tools import validacion_geometria as v


def test_forma_universo_es_cero():
    puntos = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]])
    assert v.distancia_forma(puntos, puntos) == 0


def test_regla_literal_con_limites():
    assert v.clasificar([(1.11, 1.2), (0.9, 1.1), (0.9, 1.1)]) == 'no comparable'
    assert v.clasificar([(0.9, 1.1)] * 3) == 'comparable'
    assert v.clasificar([(0.89, 1.1)] * 3) == 'indeterminado'


def test_frente_semilla_cero_reproduce_piloto():
    piloto = json.loads((v.BASE / 'docs/resultados/nsga2_piloto.json').read_text())['pliegues']
    with np.load(v.BASE / 'docs/resultados/nsga2_historia/2obj_s0.npz') as datos:
        for fold, info in piloto.items():
            for k in (16, 32, 64):
                indices, re = v.elegir_frente(datos['X_' + fold], datos['F_' + fold], k)
                esperado = min((x for x in info['frente'] if x['K'] <= k), key=lambda x: x['re_entrenamiento'])
                assert indices.tolist() == esperado['indices']
                assert np.isclose(re, esperado['re_entrenamiento'], rtol=1e-12, atol=1e-12)
