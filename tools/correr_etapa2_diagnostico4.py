"""Diagnóstico con media congelada y calibración interna del baseline."""
import hashlib
import json
import os
import resource
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from . import etapa2_probabilistico as P, utah2002_protocolo as protocolo
from .correr_etapa2_diagnostico import metricas, particiones
from .correr_etapa2_piloto import BATCH, evaluar_modelo, parametros_prior, sistema_normalizado, transformar
from .correr_piloto2 import cargar_runs
from .utah2002_io import load_geometria
from .utah2002_particiones import cargar_manifiesto, verificar_hashes

BASE = Path(__file__).resolve().parents[1]
DEST = BASE / 'docs/resultados'
GRUPOS = {'Control', 'I2', 'I3'}


def comprobar_grupos(grupos):
    assert 'I1' not in grupos and set(grupos) <= GRUPOS


class UltimaSeparada(nn.Module):
    def __init__(self, original):
        super().__init__()
        self.peso_mu = nn.Parameter(original.weight[:599].detach().clone(), requires_grad=False)
        self.sesgo_mu = nn.Parameter(original.bias[:599].detach().clone(), requires_grad=False)
        self.peso_var = nn.Parameter(original.weight[599:].detach().clone())
        self.sesgo_var = nn.Parameter(original.bias[599:].detach().clone())

    def forward(self, x):
        # Una sola multiplicación conserva exactamente la aritmética original de μ.
        return F.linear(x, torch.cat((self.peso_mu, self.peso_var)), torch.cat((self.sesgo_mu, self.sesgo_var)))


def congelar(red):
    for p in red.parameters():
        p.requires_grad_(False)
        p.grad = None
    red.decodificador[-1] = UltimaSeparada(red.decodificador[-1])


def hash_congelado(red):
    h = hashlib.sha256()
    for nombre, p in red.named_parameters():
        if not p.requires_grad:
            h.update(nombre.encode()); h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def paso_varianza(red, y, x, m, pos, opt):
    opt.zero_grad(set_to_none=True)
    mu, lv = red(y, m, pos)
    loss = P.perdida(x, mu.detach(), lv)
    if not torch.isfinite(loss): raise ValueError('NLL no finita')
    loss.backward()
    assert all(p.grad is None for p in red.parameters() if not p.requires_grad)
    permitidos = {'decodificador.4.peso_var', 'decodificador.4.sesgo_var'}
    assert {n for n, p in red.named_parameters() if p.grad is not None} == permitidos
    norma = float(torch.linalg.vector_norm(torch.stack([p.grad.norm() for p in red.parameters() if p.grad is not None])))
    opt.step()
    return float(loss.item()), norma


def calibrar(predicciones, externo='I1'):
    assert externo in ('Control', 'I1', 'I2', 'I3')
    assert set(predicciones) == set(('Control', 'I1', 'I2', 'I3')) - {externo}
    n, suma, logsum = 0, 0., 0.
    for pares in predicciones.values():
        for residual, var in pares:
            var = np.broadcast_to(var, residual.shape)
            assert np.all(var > 0)
            n += residual.size; suma += float(np.sum(residual**2 / var)); logsum += float(np.log(2*np.pi*var).sum())
    rejilla = np.logspace(-1, 1, 201)
    nll = (logsum/n + 2*np.log(rejilla) + suma/n/rejilla**2)/2
    return float(rejilla[np.argmin(nll)])


def metricas_calibradas(mu, var, x, s):
    assert np.isfinite(s) and s > 0
    return metricas(mu, var * s**2, x)


def memoria():
    m = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2
    if m >= 4: raise RuntimeError(f'memoria pico {m:.3f} GiB >= 4 GiB')
    return m


def predecir(red, y, pos, k=32, sensores=None):
    rng = np.random.default_rng(987); mus, lvs = [], []
    red.eval()
    with torch.no_grad():
        for i in range(0, len(y), BATCH):
            yy = y[i:i+BATCH]; m = np.zeros((len(yy), 192), np.float32)
            if sensores is not None: m[:, sensores] = 1
            elif k == 192: m[:] = 1
            else:
                for fila in m: fila[rng.choice(192, k, replace=False)] = 1
            mu, lv = red(torch.from_numpy(yy), torch.from_numpy(m), pos)
            mus.append(mu.numpy()); lvs.append(lv.numpy())
    return np.concatenate(mus), np.concatenate(lvs)


def evaluar(red, y, x, pos, k=32):
    mu, lv = predecir(red, y, pos, k)
    r = metricas(mu.T, np.exp(lv.T), x.T)
    ev = np.exp(lv)
    r.update(exp_min=float(ev.min()), exp_mediana=float(np.median(ev)), exp_max=float(ev.max()), saturacion=float(np.mean(np.abs(lv)>=3.9)))
    return r


def entrenar_media(datos, grupos, val, pos, pasos, log):
    comprobar_grupos(grupos); comprobar_grupos([val] if val else [])
    torch.manual_seed(0); rng = np.random.default_rng(0)
    norm = P.normalizacion(datos, grupos); y, x = transformar(datos, grupos, norm)
    if val: vy, vx = transformar(datos, [val], norm)
    red = P.modelo(); opt = torch.optim.Adam(red.parameters(), lr=1e-3); curva = []
    for paso in range(1, pasos+1):
        red.train(); idx = rng.choice(len(y), BATCH, replace=False)
        mu, _ = red(torch.from_numpy(y[idx]), torch.from_numpy(P.mascaras(BATCH, rng)), pos)
        loss = (mu-torch.from_numpy(x[idx])).square().mean()
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        if paso % 250 == 0 or paso == pasos:
            item = {'paso': paso, 'entrenamiento': {str(k): evaluar(red, y, x, pos, k) for k in (192, 32)}}
            if val: item['validacion'] = {str(k): evaluar(red, vy, vx, pos, k) for k in (192, 32)}
            curva.append(item); memoria()
            print(f'MSE {val or "final"} paso {paso}', file=log, flush=True)
    return red, norm, curva


def entrenar_varianza(red, y, x, pos, grupos, log, vy=None, vx=None, val=None, epocas=50):
    comprobar_grupos(grupos); comprobar_grupos([val] if val else [])
    antes_mu = predecir(red, vy, pos)[0] if val else None
    congelar(red); inicial = hash_congelado(red)
    if val:
        diferencia = float(np.max(np.abs(antes_mu-predecir(red, vy, pos)[0])))
        if diferencia != 0: raise RuntimeError(f'congelación falló al separar: Δμ={diferencia}')
    opt = torch.optim.Adam((p for p in red.parameters() if p.requires_grad), lr=1e-4)
    rng = np.random.default_rng(0); historia = []; mejor = float('inf'); elegida = 0; espera = 0
    for ep in range(1, epocas+1):
        inicio = time.perf_counter(); red.train(); normas=[]; suma=0.
        for idx in np.array_split(rng.permutation(len(y)), int(np.ceil(len(y)/BATCH))):
            loss, grad = paso_varianza(red, torch.from_numpy(y[idx]), torch.from_numpy(x[idx]), torch.from_numpy(P.mascaras(len(idx), rng)), pos, opt)
            suma += loss*len(idx); normas.append(grad)
        actual = hash_congelado(red)
        if actual != inicial: raise RuntimeError(f'congelación falló: hash en época {ep}: {inicial} != {actual}')
        item = {'epoca': ep, 'nll_entrenamiento': suma/len(y) + 0.5*np.log(2*np.pi), 'gradiente_norma_media': float(np.mean(normas)), 'hash_congelado': actual}
        e = evaluar(red, vy if val else y, vx if val else x, pos)
        item.update({k:e[k] for k in ('exp_min','exp_mediana','exp_max','saturacion')})
        if val:
            item['nll_validacion'] = e['nll']
            if e['nll'] < mejor: mejor=e['nll']; elegida=ep; espera=0
            else: espera+=1
        item.update(tiempo_s=time.perf_counter()-inicio, memoria_pico_gib=memoria()); historia.append(item)
        print(f'NLL {val or "final"} época {ep}: {item}', file=log, flush=True)
        if val and espera>=10: break
    if val:
        diferencia = float(np.max(np.abs(antes_mu-predecir(red, vy, pos)[0])))
        if diferencia != 0: raise RuntimeError(f'congelación falló en validación: Δμ={diferencia}')
    else: diferencia = None
    return elegida if val else epocas, historia, {'hash_antes': inicial, 'hash_despues': hash_congelado(red), 'diferencia_mu_validacion': diferencia}


def baseline_validacion(datos, rotaciones, geo, selecciones):
    pred = {}
    for val, grupos in rotaciones.items():
        comprobar_grupos(grupos); comprobar_grupos([val]); norm = P.normalizacion(datos, grupos)
        y, x = transformar(datos, [val], norm); a, off = sistema_normalizado(geo['A'], norm)
        prior, cov = parametros_prior(datos, grupos, norm, .1); pred[val] = []
        for indices in selecciones.values():
            mu, var = P.posterior_gaussiano(a[indices], y[:, indices].T-off[indices,None], prior, cov, .001)
            residual = (x.T-mu)*norm['x_desviacion'][:,None]
            pred[val].append((residual, var[:,None]*norm['x_desviacion'][:,None]**2))
    s = calibrar(pred)
    return s


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    torch.set_num_threads(1); inicio = time.perf_counter()
    root = os.environ['UTAH2002_DIR']
    assert root == '/home/carlos/Documents/ECG_PROJ/Clase/Dataset/Utah-2002-05-15'
    salida = DEST/'etapa2_diagnostico4.json'; logpath = DEST/'etapa2_diagnostico4.log'
    figs = [DEST/'figuras/etapa2_diagnostico4_curvas.png', DEST/'figuras/etapa2_diagnostico4_calibracion.png']
    if any(p.exists() for p in [salida, logpath, *figs]): raise FileExistsError('salida existente')
    hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in DEST.rglob('*') if p.is_file()}
    resultado = {'estado':'en_curso', 'entrenamiento':{}, 'validacion_interna':{}, 'prueba_externa':{}, 'fuga':{}, 'torch_version':torch.__version__}
    with logpath.open('x', encoding='utf8', buffering=1) as log:
        try:
            if verificar_hashes(root, cargar_manifiesto(BASE/'tools/utah2002_manifest.json')): raise ValueError('dataset no coincide con manifiesto')
            externo, rotaciones = particiones(); comprobar_grupos(externo)
            assert set(externo)==GRUPOS and set(rotaciones)==GRUPOS
            for val, grupos in rotaciones.items():
                comprobar_grupos(grupos); comprobar_grupos([val]); assert set(grupos)==GRUPOS-{val}
            geo = protocolo.geometria_electrodos(root)
            pos = np.asarray(load_geometria(root)['tank_192']['pts'], float).T
            pos = torch.from_numpy(((pos-pos.mean(axis=0))/pos.std(axis=0)).astype('float32'))
            _, datos = cargar_runs(root, externo); assert set(datos)==GRUPOS and 'I1' not in datos
            selecciones = {m: protocolo.seleccion(geo,m,32,0)[0] for m in protocolo.METODOS}
            s = baseline_validacion(datos, rotaciones, geo, selecciones)
            sello = hashlib.sha256(json.dumps({'s':s,'grupos':sorted(GRUPOS),'criterio':'NLL'},sort_keys=True).encode()).hexdigest()
            resultado['validacion_interna']['calibracion'] = {'s':s, 'sha256':sello, 'grupos':sorted(GRUPOS), 'criterio':'NLL gaussiana media en unidades originales', 'rejilla':'logspace(-1,1,201)', 'delta':.1, 'sigma2':.001}
            print(f'Calibración interna congelada: s={s}, hash={sello}',file=log,flush=True)
            modelos={}; normas={}; curvas={}; elegidos={}
            for val, grupos in rotaciones.items():
                red, norm, curva = entrenar_media(datos, grupos, val, pos, 3000, log)
                # La selección se realiza con K=32; K=192 se registra por separado.
                elegido = min(curva, key=lambda r:r['validacion']['32']['rmse'])['paso']
                modelos[val]=red; normas[val]=norm; curvas[val]=curva; elegidos[val]=elegido
            paso_final = int(np.median(list(elegidos.values())))
            resultado['validacion_interna']['media']={'curvas':curvas,'pasos_elegidos':elegidos,'criterio':'RMSE K=32, semilla 987','paso_final_mediana':paso_final}
            # Cada rama de varianza parte del modelo de su rotación reentrenado al paso seleccionado globalmente.
            vh={}; eps={}; verificaciones={}
            for val, grupos in rotaciones.items():
                red, norm, _ = entrenar_media(datos, grupos, val, pos, paso_final, log)
                y,x=transformar(datos,grupos,norm); vy,vx=transformar(datos,[val],norm)
                ep,h,ver=entrenar_varianza(red,y,x,pos,grupos,log,vy,vx,val)
                vh[val]=h; eps[val]=ep; verificaciones[val]=ver
            ep_final=int(np.median(list(eps.values())))
            resultado['validacion_interna']['varianza']={'epocas_elegidas':eps,'epoca_final_mediana':ep_final,'curvas':vh,'congelacion':verificaciones}
            red, norm, curva = entrenar_media(datos, externo, None, pos, paso_final, log)
            resultado['entrenamiento']['media']={'curva':curva,'pasos':paso_final}
            y,x=transformar(datos,externo,norm)
            # Todas las decisiones y la calibración se han cerrado antes de cargar I1.
            assert set(datos)==GRUPOS and 'I1' not in datos and set(rotaciones)==GRUPOS
            assert resultado['validacion_interna']['calibracion']['sha256']==sello
            runs_i1, datos_i1=cargar_runs(root,['I1'])
            yi,xi=transformar(datos_i1,['I1'],norm)
            antes={m:predecir(red,yi,pos,sensores=idx)[0] for m,idx in selecciones.items()}
            _, hist_final, congelacion=entrenar_varianza(red,y,x,pos,externo,log,epocas=ep_final)
            diferencias={m:float(np.max(np.abs(antes[m]-predecir(red,yi,pos,sensores=idx)[0]))) for m,idx in selecciones.items()}
            congelacion['diferencia_mu_I1_por_metodo']=diferencias
            resultado['entrenamiento']['varianza']={'epocas':ep_final,'curva':hist_final,'congelacion':congelacion}
            if any(v != 0 for v in diferencias.values()): raise RuntimeError(f'congelación falló en I1: {diferencias}')
            a, off=sistema_normalizado(geo['A'],norm); prior,cov=parametros_prior(datos,externo,norm,.1)
            resultados={}
            for metodo, idx in selecciones.items():
                acum={k:[] for k in ('x','mu','var','bm','bv')}
                for _,run in runs_i1['I1']:
                    mu,var=evaluar_modelo(red,norm,run,idx,pos)
                    yn=(run['torso'][idx]-norm['y_media'][idx,None])/norm['y_desviacion'][idx,None]
                    bm,bv=P.posterior_gaussiano(a[idx],yn-off[idx,None],prior,cov,.001)
                    bm=bm*norm['x_desviacion'][:,None]+norm['x_media'][:,None]
                    bv=np.broadcast_to(bv[:,None]*norm['x_desviacion'][:,None]**2,bm.shape)
                    for k,v in zip(acum,(run['cage'],mu,var,bm,bv)): acum[k].append(v)
                v={k:np.concatenate(v,axis=1) for k,v in acum.items()}
                resultados[metodo]={'red':metricas(v['mu'],v['var'],v['x']), 'baseline_antes':metricas_calibradas(v['bm'],v['bv'],v['x'],1.), 'baseline_despues':metricas_calibradas(v['bm'],v['bv'],v['x'],s)}
            resultado['prueba_externa']={'grupo':'I1','K':32,'semilla':0,'por_metodo':resultados}
            resultado['fuga']={'I1_excluido_normalizacion_entrenamiento_seleccion_calibracion_parada':True,'calibracion_congelada_antes_de_cargar_I1':True,'grupos_ajuste_externo':externo,'rotaciones':rotaciones}
            fig,axs=plt.subplots(2,3,figsize=(15,8))
            for val,curva in curvas.items():
                for k,ax in [('rmse',axs[0,0]),('cc',axs[0,1])]:
                    for grupo,estilo in [('entrenamiento','-'),('validacion','--')]:
                        ax.plot([r['paso'] for r in curva],[r[grupo]['32'][k] for r in curva],estilo,label=f'{val} {grupo}')
                h=vh[val]
                for key,ax in [('nll_validacion',axs[0,2]),('exp_mediana',axs[1,0]),('saturacion',axs[1,1])]:
                    ax.plot([r['epoca'] for r in h],[r[key] for r in h],label=val)
                axs[0,2].plot([r['epoca'] for r in h],[r['nll_entrenamiento'] for r in h],linestyle='--',label=f'{val} entrenamiento')
                axs[1,0].fill_between([r['epoca'] for r in h],[r['exp_min'] for r in h],[r['exp_max'] for r in h],alpha=.08)
            for ax,t in zip(axs.flat,['RMSE K=32','CC K=32','NLL','exp(ℓ): mediana y rango','Saturación |ℓ|≥3.9','']):
                ax.set_title(t)
                if t: ax.legend(fontsize='x-small')
            axs[1,2].axis('off'); fig.tight_layout(); fig.savefig(figs[0]); plt.close(fig)
            fig,ax=plt.subplots(figsize=(9,5)); met=list(resultados); xx=np.arange(len(met)); width=.12
            for j,nivel in enumerate(('50','90','95')):
                for z,grupo in enumerate(('baseline_antes','baseline_despues')):
                    ax.bar(xx+(j*2+z-2.5)*width,[resultados[m][grupo]['cobertura'][nivel] for m in met],width,label=f'{nivel}% {"antes" if z==0 else "después"}')
            ax.set_xticks(xx,met,rotation=15); ax.set_ylabel('Cobertura'); ax.legend(fontsize='small'); fig.tight_layout(); fig.savefig(figs[1]); plt.close(fig)
            resultado['estado']='completado'
        except Exception as e:
            resultado['estado']='error'; resultado['error']=f'{type(e).__name__}: {e}'
            print(resultado['error'],file=log,flush=True)
            raise
        finally:
            resultado['tiempo_total_s']=time.perf_counter()-inicio
            resultado['memoria_pico_gib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**2
            resultado['hashes_resultados_previos']=hashes
            resultado['hashes_resultados_previos_sin_cambios']=all(Path(p).is_file() and hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in hashes.items())
            salida.write_text(json.dumps(resultado,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')
            print(f"Estado: {resultado['estado']}; tiempo: {resultado['tiempo_total_s']:.2f}s",file=log,flush=True)


if __name__ == '__main__': main()
