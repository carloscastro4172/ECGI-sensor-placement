import numpy as np
import torch
from tools import etapa2_probabilistico as P
from tools.correr_etapa2_diagnostico import metricas
from tools.correr_etapa2_diagnostico4 import congelar, hash_congelado, paso_varianza, calibrar, metricas_calibradas


def test_congelacion_y_media_identica():
    torch.manual_seed(1)
    red = P.modelo()
    y = torch.randn(4, 192); m = torch.ones_like(y); pos = torch.randn(192, 3); x = torch.randn(4, 599)
    antes = red(y, m, pos)[0].detach().clone()
    congelar(red)
    assert torch.equal(antes, red(y, m, pos)[0])
    h = hash_congelado(red)
    opt = torch.optim.Adam((p for p in red.parameters() if p.requires_grad), lr=1e-4)
    paso_varianza(red, y, x, m, pos, opt)
    assert h == hash_congelado(red)
    assert torch.equal(antes, red(y, m, pos)[0])
    assert all(p.grad is None for p in red.parameters() if not p.requires_grad)


def test_calibracion_excluye_i1():
    pred = {'Control': [(np.ones((2, 3)), np.ones((2, 1)))], 'I2': [(np.ones((2, 3))*2, np.ones((2, 1)))], 'I3': [(np.ones((2, 3))*3, np.ones((2, 1)))]}
    s = calibrar(pred)
    pred['I1'] = [(np.ones((2, 3))*999, np.ones((2, 1)))]
    try:
        calibrar(pred)
    except AssertionError:
        pass
    else:
        raise AssertionError('I1 debe rechazarse')
    del pred['I1']
    assert calibrar(pred) == s


def test_escala_uno_no_altera_metricas():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(5, 8)); mu = rng.normal(size=x.shape); var = np.ones_like(x)
    assert metricas_calibradas(mu, var, x, 1.) == metricas(mu, var, x)


def test_calibracion_no_cambia_al_alterar_frames_i1():
    from tools.correr_etapa2_diagnostico4 import baseline_validacion
    rng = np.random.default_rng(7)
    datos = {g: (rng.normal(size=(192, 5)), rng.normal(size=(599, 5))) for g in ('Control', 'I2', 'I3', 'I1')}
    rotaciones = {g: sorted({'Control', 'I2', 'I3'} - {g}) for g in ('Control', 'I2', 'I3')}
    geo = {'A': rng.normal(scale=.03, size=(192, 599))}
    selecciones = {'aleatorio': np.arange(32)}
    original = baseline_validacion(datos, rotaciones, geo, selecciones)
    datos['I1'] = (np.full((192, 5), 1e9), np.full((599, 5), -1e9))
    assert baseline_validacion(datos, rotaciones, geo, selecciones) == original
