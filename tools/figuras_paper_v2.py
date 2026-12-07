"""Figuras de la revisión. Ejecutar: python -m tools.figuras_paper_v2."""
import csv
import hashlib
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
import numpy as np
from scipy.io import loadmat

from . import utah2002_protocolo as protocolo
from . import seleccion_electrodos as se
from .utah2002_runs import load_run
from .utah2002_tikhonov import _factor, _reconstruir, metricas
from .correr_tikhonov_ponderado import malla_torso

BASE = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ['UTAH2002_DIR'])
OUT = BASE / 'docs/archivo/paper_v2/figuras'
COLORS = {'aleatorio':'#1f77b4', 'voronoi':'#e6ab02', 'dopt':'#1b9e77', 'hibrido':'#d62728', 'nsga2':'#7b3294', 'completo':'#000000'}
LABELS = {'aleatorio':'Aleatorio', 'voronoi':'Voronoi', 'dopt':'D-óptimo', 'hibrido':'GeoSel', 'nsga2':'NSGA-II', 'completo':'Completo (192)'}
MARK = {'aleatorio':'o', 'voronoi':'s', 'dopt':'^', 'hibrido':'D', 'nsga2':'P'}
METHODS = tuple(COLORS)[:4]
plt.rcParams.update({'font.size':8, 'axes.titlesize':9, 'axes.labelsize':8, 'xtick.labelsize':8, 'ytick.labelsize':8, 'legend.fontsize':8, 'pdf.fonttype':42})


def read_json(path):
    return json.loads((BASE / path).read_text())


def read_csv(path):
    with (BASE / path).open() as f:
        return list(csv.DictReader(f))


def save(fig, name):
    fig.savefig(OUT / (name + '.pdf'))
    fig.savefig(OUT / 'preview' / (name + '.png'), dpi=180)
    plt.close(fig)


def sources(paths):
    return {str(p.relative_to(BASE) if p.is_relative_to(BASE) else p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def agg(data, method, k, metric):
    return next(r['metricas'][metric] for r in data['agregados'] if r['metodo'] == method and r['K'] == k)


def figure1(comp, geo):
    entries = comp['resultados']
    def entry(m, k):
        return next(e for e in entries if e['metodo'] == m and e['K'] == k and e['prueba'] == 'Control' and e['seed'] == 0)
    h, full = entry('hibrido',32), entry('completo',192)
    run = 3
    d = load_run(ROOT, 'Control', run)
    y, x = d['torso'], d['cage']
    s = protocolo.seleccion(geo, 'hibrido', 32, 0)[0]
    assert s.tolist() == h['indices']
    lh, lf = h['principal']['lambda'], full['principal']['lambda']
    rec_full = _reconstruir(_factor(geo['A']), y, lf)
    rec_h = _reconstruir(_factor(geo['A'][s]), y[s], lh)
    run_re = metricas(rec_full, x)['re']
    table_re = next(r['re'] for r in full['principal']['por_run'] if r['run'] == run)
    assert np.isclose(run_re, table_re, atol=1e-10)
    norms_x = np.linalg.norm(x, axis=0)
    valid = norms_x > 0
    errors = np.full(norms_x.shape, np.nan)
    errors[valid] = np.linalg.norm(rec_full[:, valid]-x[:, valid], axis=0) / norms_x[valid]
    frame = int(np.nanargmin(np.abs(errors-np.nanmedian(errors))))
    assert np.isclose(errors[frame], metricas(rec_full[:, frame:frame+1], x[:, frame:frame+1])['re'])
    cage = loadmat(ROOT/'Meshes/cage.mat', squeeze_me=True, struct_as_record=False)['cage']
    v, faces = np.asarray(cage.node).T, np.asarray(cage.face).T.astype(int)-1
    arrays = [x[:,frame], rec_h[:,frame], rec_full[:,frame], abs(rec_h[:,frame]-x[:,frame])]
    lim = max(np.max(np.abs(z)) for z in arrays[:3])
    norms = [Normalize(-lim,lim)]*3+[Normalize(0, arrays[3].max())]
    fig = plt.figure(figsize=(6.5,3.5))
    for i, (z, norm, title) in enumerate(zip(arrays,norms,['a  Real','b  Híbrido · 32','c  Completo · 192','d  Error absoluto'])):
        ax = fig.add_subplot(1,4,i+1,projection='3d')
        surf = ax.plot_trisurf(v[:,0],v[:,1],v[:,2],triangles=faces, linewidth=0, antialiased=False, shade=False)
        cmap = plt.get_cmap('viridis' if i == 3 else 'coolwarm')
        surf.set_facecolors(cmap(norm(z[faces].mean(axis=1))))
        ax.view_init(20,-65); ax.set_box_aspect(np.ptp(v,axis=0)); ax.set_axis_off(); ax.set_title(title)
        cb=fig.colorbar(ScalarMappable(norm=norm,cmap=cmap),ax=ax,orientation='horizontal',fraction=.046,pad=.02)
    fig.text(.5,.09,'Potencial y error: unidad no declarada',ha='center',fontsize=8)
    fig.text(.5,.025,f'Control, run {run}, frame {frame} (índice desde 0): frame cuyo RE con 192 electrodos está más cerca de la mediana del run.',ha='center',fontsize=8)
    fig.subplots_adjust(left=.02,right=.98,top=.88,bottom=.2,wspace=.07)
    save(fig,'F1_motivacion')
    return {'K':[32,192], 'semilla':0, 'pliegue':'Control','run':run,'frame_indice_desde_cero':frame,'regla':'RE completo más próximo a la mediana del run', 'lambda_hibrido':lh,'lambda_completo':lf,'re_frame_completo':float(errors[frame]),'re_run_completo_calculado':run_re,'re_run_tabla':table_re,'frames_con_norma_cero_excluidos':int((~valid).sum()),'limitacion':'La tabla contiene RE por run, no por frame; se verifica RE del run y el frame por cálculo independiente. Unidad de potencial no declarada en el dataset.'}


def detalle_celdas(geo):
    centros, dueno = se.asignacion_voronoi(geo['D'], 32)
    A = geo['A']
    M = geo['lambda0'] * np.eye(A.shape[1])
    elegidos, ganancias = [], []
    for t in range(32):
        candidatos = np.flatnonzero(dueno == t)
        g = se._ganancias_dopt(M, A[candidatos])
        elegido = int(candidatos[np.argmax(g)])
        elegidos.append(elegido); ganancias.append((candidatos, g))
        M += np.outer(A[elegido], A[elegido])
    return centros, dueno, elegidos, ganancias


def figure2(geo):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    v, faces = malla_torso(ROOT)
    centros, dueno, elegidos, ganancias = detalle_celdas(geo)
    edges = np.vstack([faces[:,[0,1]], faces[:,[1,2]], faces[:,[2,0]]])
    weights = np.linalg.norm(v[edges[:,0]]-v[edges[:,1]], axis=1)
    graph = coo_matrix((np.r_[weights,weights], (np.r_[edges[:,0],edges[:,1]],np.r_[edges[:,1],edges[:,0]])),shape=(len(v),len(v))).tocsr()
    dist = dijkstra(graph, directed=False, indices=geo['idx'][centros])
    owner = np.argmin(dist, axis=0)
    palette = plt.get_cmap('Paired').colors
    fig = plt.figure(figsize=(6.5,4.5))
    ax = fig.add_subplot(121, projection='3d')
    surf = ax.plot_trisurf(*v.T, triangles=faces, linewidth=.1, edgecolor='#888888', shade=False)
    face_owner = np.array([np.bincount(owner[face],minlength=32).argmax() for face in faces])
    surf.set_facecolors([palette[t % 12] for t in face_owner])
    pts=v[geo['idx']]
    ax.view_init(18,-65); ax.set_box_aspect(np.ptp(v,axis=0)); ax.set_axis_off(); ax.set_title('a  Celdas geodésicas')
    from mpl_toolkits.mplot3d import proj3d
    fig.canvas.draw()
    projected = [proj3d.proj_transform(*pts[c], ax.get_proj())[:2] for c in centros]
    coords = [ax.transAxes.inverted().transform(ax.transData.transform(p)) for p in projected]
    for side in (0, 1):
        group = sorted((i for i, xy in enumerate(coords) if (xy[0] >= .5) == bool(side)), key=lambda i: -coords[i][1])
        for rank, i in enumerate(group):
            y = .96 - .92 * rank / max(len(group)-1, 1)
            ax.annotate(str(i+1), xy=coords[i], xycoords='axes fraction', xytext=(.02 if side == 0 else .98, y), textcoords='axes fraction', ha='left' if side == 0 else 'right', va='center', fontsize=8, arrowprops=dict(arrowstyle='-',lw=.3,color='#555555'))
    # Tres celdas próximas en la vista y con varios candidatos.
    eligible=[i for i in range(32) if len(ganancias[i][0]) >= 4]
    anchor=eligible[0]
    near=sorted(eligible, key=lambda i: geo['D'][centros[anchor],centros[i]])[:3]
    ax=fig.add_subplot(122, projection='3d')
    allg=np.concatenate([ganancias[i][1] for i in near]); norm=Normalize(allg.min(),allg.max())
    for i, marker in zip(near, ('o','s','^')):
        ids,g=ganancias[i]
        ax.scatter(*pts[ids].T,c=g,cmap='viridis',norm=norm,s=30,marker=marker,edgecolors='black',linewidths=.4,label=f'Celda {i+1}')
        ax.scatter(*pts[elegidos[i]],marker='*',s=180,c=[plt.cm.viridis(norm(g[np.argmax(g)]))],edgecolors='black',linewidths=1.1)
        ax.text(*pts[centros[i]],str(i+1),fontsize=9)
    ax.view_init(18,-65); ax.set_axis_off(); ax.set_title('b  Candidatos y elegidos')
    ax.legend(loc='upper right',fontsize=8,frameon=False)
    fig.colorbar(ScalarMappable(norm=norm,cmap='viridis'),ax=ax,orientation='horizontal',fraction=.04,pad=.01,label='Ganancia D')
    fig.text(.5,.03,'Colores de celda: paleta cíclica de 12; estrella: electrodo elegido.',ha='center',fontsize=8)
    fig.subplots_adjust(left=.01,right=.99,top=.91,bottom=.22,wspace=.05)
    save(fig,'F2_metodo')
    return {'centros':centros,'celdas_zoom':near,'seleccion':elegidos}


def nsga_datos(geo):
    # E1 ejecuta una escritura al importarse; se intercepta para mantener los JSON intactos.
    import contextlib, io, runpy
    from unittest.mock import patch
    with patch.object(Path, 'write_text', return_value=0), contextlib.redirect_stdout(io.StringIO()):
        e1 = runpy.run_module('tools.revision_e1_nsga2_vs_completo')
    assert e1['resumen']['comprobacion_semilla0_K32_max_abs_dif'] < 1e-4
    datos = protocolo.cargar_datos(ROOT, e1['PLIEGUES'])
    results = {k:{'re':[], 'cc':[]} for k in e1['KS']}
    for k in e1['KS']:
        for seed in range(5):
            history=read_json(f'docs/resultados/nsga2_historia/2obj_s{seed}.json')
            for fold in e1['PLIEGUES']:
                elegido=min((r for r in history[fold] if r['K'] <= k),key=lambda r:r['re_entrenamiento'])
                ids=np.asarray(elegido['indices']); y,x=datos[fold]
                values=metricas(_reconstruir(_factor(geo['A'][ids]),y[ids],elegido['lambda']),x)
                assert abs(values['re']-elegido['re_prueba']) < 1e-6
                results[k]['re'].append(elegido['re_prueba']); results[k]['cc'].append(values['cc'])
    return results


def figure4(comp,e2,geo):
    nsga=nsga_datos(geo)
    fig, axes=plt.subplots(1,3,figsize=(6.5,3.7))
    ks=[16,32,64,96]
    for j,metric in enumerate(('re','cc')):
        ax=axes[j]
        for m in METHODS:
            means=[]
            for k in ks:
                z=agg(comp,m,k,metric); means.append(z['media'])
                ax.scatter(np.full(4,k)+np.linspace(-2,2,4),list(z['por_fold'].values()),s=9,color=COLORS[m],alpha=.5)
            ax.plot(ks,means,color=COLORS[m],marker=MARK[m],markersize=5,lw=1,label=LABELS[m])
        for k in (16,32,64):
            vals=np.array(nsga[k][metric]).reshape(5,4).mean(axis=0)
            ax.scatter(np.full(4,k)+np.linspace(-2,2,4),vals,s=9,color=COLORS['nsga2'],alpha=.65)
        ax.plot([16,32,64],[np.mean(nsga[k][metric]) for k in (16,32,64)],color=COLORS['nsga2'],marker=MARK['nsga2'],markersize=5,lw=1,label='NSGA-II')
        ax.axhline(agg(comp,'completo',192,metric)['media'],color=COLORS['completo'],ls='--',lw=1,label=LABELS['completo'])
        ax.set(xlabel='Electrodos K',ylabel=metric.upper(),xticks=ks,title=('a  Error relativo' if j==0 else 'b  Correlación'))
    ax=axes[2]; ps=[.1,.2,.3,.4]
    for m in METHODS:
        d=e2['resultados']['32'][m]
        ax.plot(ps,[np.mean(d['perdida_informativa'][str(p)]) for p in ps],color=COLORS[m],marker=MARK[m],markersize=5,lw=1)
        ax.axhline(np.mean(d['intacto']),color=COLORS[m],ls=':',lw=.8)
    ax.set(xlabel='Tasa de pérdida',ylabel='RE',xticks=ps,title='c  Pérdida informativa')
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',ncol=3,frameon=False,bbox_to_anchor=(.5,.105))
    fig.text(.5,.025,'Puntos pequeños: pliegues; símbolos grandes: media. NSGA-II: media de 5 semillas,\nK en {16, 32, 64}; no se evaluó con pérdida. Líneas punteadas: intacto.',ha='center',fontsize=8)
    fig.subplots_adjust(left=.075,right=.99,top=.9,bottom=.4,wspace=.55)
    save(fig,'F4_resultados')
    values={m:agg(comp,m,32,'re')['media'] for m in ('hibrido','aleatorio')}; values['completo']=agg(comp,'completo',192,'re')['media']; values['nsga2']=np.mean(nsga[32]['re'])
    print('F4 RE:', values)
    return values


def figure5(rows, units):
    fig, axes=plt.subplots(1,2,figsize=(6.5,3.4),sharey=True)
    numbers={}
    for j,metric in enumerate(('cobertura_media','fill_distance')):
        ax=axes[j]
        for i,m in enumerate((*METHODS, 'nsga2')):
            if m=='nsga2':
                data=[float(r[metric]) for r in units if r['metodo']==m and r['K']=='32']; assert len(data)==20
                value=float(np.mean(data)); origin='validacion/unidades.csv, media de 20 unidades'
            else:
                value=float(next(r[metric] for r in rows if r['metodo']==m and r['K']=='32' and r['pliegue']=='geom')); origin='metricas.csv'
            if m=='aleatorio':
                data=[float(r[metric]) for r in units if r['metodo']==m and r['K']=='32']; assert len(data)==20
                ax.plot([min(data),max(data)],[i,i],color=COLORS[m],lw=4,alpha=.35)
                assert np.isclose(value,np.mean(data))
            ax.scatter(value,i,color=COLORS[m],marker=MARK[m],s=36,zorder=3)
            numbers.setdefault(m,{})[metric]={'valor_mm':value,'fuente':origin, **({'min_mm':min(data),'max_mm':max(data)} if m=='aleatorio' else {})}
        ax.set(xlabel=('Cobertura media (mm)' if j==0 else 'Fill distance (mm)'),yticks=range(5),yticklabels=[LABELS[m] for m in (*METHODS, 'nsga2')],title=('a  Cobertura' if j==0 else 'b  Distancia máxima'))
        ax.invert_yaxis() if j==0 else None
    fig.text(.5,.01,'Aleatorio: media y rango de 20 semillas; NSGA-II: media de 20 unidades.',ha='center',fontsize=8)
    fig.tight_layout(rect=(0,.06,1,1)); save(fig,'F5_geometria')
    return {'K':32,'datos':numbers,'banda':'rango mínimo–máximo de 20 semillas','unidades':'Se conservan mm según la especificación y los artefactos geométricos; la documentación del dataset no confirma las unidades de coordenadas.'}


def figure6(e3):
    fig,axes=plt.subplots(1,3,figsize=(6.5,3.8),sharey=True)
    numbers={}; names=['gaussiano','escala','conformal']; labels=['Gaussiano','Escala','Conformal']
    for ax,level in zip(axes,('50','90','95')):
        numbers[level]={}
        for j,name in enumerate(names):
            for i,m in enumerate(METHODS):
                val=e3['prueba_externa']['agregados'][m][level][name]['corregido']['media_runs']['cobertura']
                lo,hi=e3['bootstrap']['ic95_percentil'][m][level][name]['cobertura']
                ax.errorbar(j+(i-1.5)*.14,val,yerr=[[val-lo],[hi-val]],fmt=MARK[m],color=COLORS[m],ms=4,lw=.8,capsize=2)
                numbers[level].setdefault(name,{})[m]={'cobertura':val,'ic95':[lo,hi]}
        ax.axhline(int(level)/100,color='black',ls='--',lw=.8)
        ax.set(title=f'{level} % nominal',xticks=range(3),xticklabels=labels,ylim=(.40,1.04),xlabel='Intervalo')
        ax.tick_params(axis='x',labelrotation=35)
    axes[0].set_ylabel('Cobertura empírica (fracción)')
    handles=[plt.Line2D([],[],color=COLORS[m],marker=MARK[m],ls='',label=LABELS[m]) for m in METHODS]
    fig.legend(handles=handles,loc='lower center',ncol=4,frameon=False,bbox_to_anchor=(.5,.02))
    fig.text(.5,.03,'I1, K=32, semilla 0; barras: IC95 bootstrap sobre runs.',ha='center',fontsize=8)
    fig.subplots_adjust(left=.09,right=.99,top=.9,bottom=.34,wspace=.13)
    save(fig,'F6_incertidumbre')
    return {'K':32,'semilla':0,'pliegue':'I1','alpha':'1 − nominal','datos':numbers,'bootstrap':'IC95 percentil sobre 10 runs, 2000 remuestreos'}


def main():
    OUT.mkdir(parents=True,exist_ok=True); (OUT/'preview').mkdir(exist_ok=True)
    comp=read_json('docs/resultados/comparacion_completa.json')
    e2=read_json('docs/resultados/revision/e2_perdidas.json')
    geo=protocolo.geometria_electrodos(ROOT)
    figure2(geo)
    figure4(comp,e2,geo)

if __name__ == '__main__':
    main()
