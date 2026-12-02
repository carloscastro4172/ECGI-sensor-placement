import numpy as np
from tools.revision_b_perdida_geodesica import numero_perdidos, perdida_contigua


def test_redondeo_mitad_hacia_arriba():
    assert numero_perdidos(5, 0.1) == 1
    assert numero_perdidos(16, 0.2) == 3


def test_contigua_respeta_seleccion_y_desempata_por_indice():
    S = np.array([1, 3, 4, 6])
    D = np.abs(np.arange(7)[:, None] - np.arange(7)[None, :])
    assert perdida_contigua(S, D, 4, 3).tolist() == [4, 3, 6]
