"""Componentes probabilísticos de la etapa 2; arreglos con frames en columnas."""
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.special import ndtr

from .utah2002_tikhonov import metricas


def normalizacion(datos, grupos):
    resultado = {}
    for i, nombre in enumerate(('y', 'x')):
        valores = np.concatenate([datos[g][i] for g in grupos], axis=1)
        resultado[nombre + '_media'] = valores.mean(axis=1)
        desviacion = valores.std(axis=1)
        resultado[nombre + '_desviacion'] = np.where(desviacion > 0, desviacion, 1.0)
    return resultado


def mascaras(n, rng, electrodos=192):
    if electrodos != 192:
        raise ValueError('se requieren 192 electrodos')
    ks = rng.choice((16, 32, 64, 96, 192), size=n)
    salida = np.zeros((n, electrodos), dtype=np.float32)
    for fila, k in enumerate(ks):
        salida[fila, rng.choice(electrodos, size=k, replace=False)] = 1
    return salida


def modelo():
    import torch
    from torch import nn

    class Red(nn.Module):
        def __init__(self):
            super().__init__()
            self.codificador = nn.Sequential(nn.Linear(6, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU())
            self.decodificador = nn.Sequential(nn.Linear(65, 256), nn.SiLU(), nn.Linear(256, 256), nn.SiLU(), nn.Linear(256, 1198))

        def forward(self, y, m, posicion):
            k = m.sum(dim=1, keepdim=True)
            fraccion = k / 192
            posiciones = posicion.unsqueeze(0).expand(y.shape[0], -1, -1)
            tokens = torch.cat(((y * m).unsqueeze(-1), m.unsqueeze(-1), posiciones,
                                fraccion.unsqueeze(1).expand(-1, y.shape[1], -1)), dim=-1)
            h = (self.codificador(tokens) * m.unsqueeze(-1)).sum(dim=1) / k.clamp_min(1)
            mu, lv = self.decodificador(torch.cat((h, fraccion), dim=1)).chunk(2, dim=1)
            return mu, 4 * torch.tanh(lv / 4)
    return Red()


def perdida(x, mu, logvar):
    import torch
    return (0.5 * (logvar + (x - mu).square() * torch.exp(-logvar))).mean()


def posterior_gaussiano(a, y, media, covarianza, sigma2):
    a, y, media, covarianza = map(np.asarray, (a, y, media, covarianza))
    if not np.isfinite(sigma2) or sigma2 <= 0:
        raise ValueError('sigma2 debe ser positivo y finito')
    producto = covarianza @ a.T
    factor = cho_factor(a @ producto + sigma2 * np.eye(a.shape[0]), lower=True)
    mu = media[:, None] + producto @ cho_solve(factor, y - (a @ media)[:, None])
    var = np.diag(covarianza) - np.sum(producto * cho_solve(factor, producto.T).T, axis=1)
    return mu, np.maximum(var, 0)


def ensemble(medias, logvarianzas):
    medias, logvarianzas = np.asarray(medias), np.asarray(logvarianzas)
    media = medias.mean(axis=0)
    return media, np.exp(logvarianzas).mean(axis=0), ((medias - media) ** 2).mean(axis=0)


def metricas_probabilisticas(mu, var, x):
    mu, var, x = np.broadcast_arrays(mu, var, x)
    if np.any(var <= 0) or not np.isfinite(var).all():
        raise ValueError('varianza no positiva o no finita')
    sigma = np.sqrt(var)
    z = (x - mu) / sigma
    pit = np.sort(ndtr(z).ravel())
    n = pit.size
    ks = max(np.max(np.arange(1, n + 1) / n - pit), np.max(pit - np.arange(n) / n))
    salida = metricas(mu, x)
    salida.update(nll=float(np.mean((np.log(2 * np.pi * var) + z ** 2) / 2)),
                  cobertura={str(nivel): float(np.mean(np.abs(z) <= limite)) for nivel, limite in
                             ((50, 0.6744897501960817), (90, 1.6448536269514722), (95, 1.959963984540054))},
                  pit_ks=float(ks), pit_histograma=np.histogram(pit, bins=10, range=(0, 1))[0].tolist(),
                  nitidez=float(sigma.mean()))
    return salida
