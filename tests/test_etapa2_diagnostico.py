import numpy as np
import pytest
import torch

from tools import correr_etapa2_diagnostico as D


def test_rotaciones_excluyen_i1():
    externo, rotaciones = D.particiones()
    assert set(externo) == {'Control', 'I2', 'I3'}
    for val, ajuste in rotaciones.items():
        assert 'I1' not in ajuste and val != 'I1' and val not in ajuste


def test_seleccion_solo_nll_validacion():
    candidatos = [{'delta': 0.1, 'sigma2': 0.01, 'nll_validacion': [2, 2, 2], 'nll_prueba': -100},
                  {'delta': 0.01, 'sigma2': 0.1, 'nll_validacion': [1, 1, 1], 'nll_prueba': 100}]
    assert D.elegir_baseline(candidatos)['sigma2'] == 0.1


def test_sobreajuste_red_sin_gradiente_no_supera():
    class Constante(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.p = torch.nn.Parameter(torch.tensor(0.0))
        def forward(self, y, m, pos):
            z = self.p * 0 + torch.zeros((len(y), 599))
            return z, z
    rng = np.random.default_rng(0)
    y = rng.normal(size=(256, 192)).astype('float32')
    x = rng.normal(size=(256, 599)).astype('float32')
    r = D.sobreajuste(y, x, np.zeros((192, 3), 'float32'), modelo=Constante(), pasos=3)
    assert not r['superada']
    assert r['gradiente_maximo_por_paso'] == [0.0] * 3
