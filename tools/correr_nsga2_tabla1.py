import json,time
from pathlib import Path
import numpy as np
from tools.utah2002_io import load_bem
from tools.utah2002_protocolo import datos_grupo
from tools.correr_nsga2_metricas import reevaluar
root=Path('Dataset/Utah-2002-05-15'); dest=Path('docs/resultados/nsga2_tabla1_metricas.json'); t=time.perf_counter()
if dest.exists(): raise FileExistsError(dest)
e1=json.loads(Path('docs/resultados/revision/e1_nsga2_vs_completo.json').read_text()); histories=[json.loads(Path(f'docs/resultados/nsga2_historia/2obj_s{s}.json').read_text()) for s in range(5)]
a=load_bem(root); registros=[]; diferencias=[]
for fold in ('Control','I1','I2','I3'):
 y,x=datos_grupo(root,fold)
 for seed in range(5):
  for k in (16,32,64):
   sol=min((r for r in histories[seed][fold] if r['K']<=k),key=lambda r:r['re_entrenamiento'])
   m=reevaluar(a,y,x,sol); diferencias.append(abs(m['re']-sol['re_prueba']))
   registros.append({'pliegue':fold,'semilla':seed,'K':k,'indices':sol['indices'],'lambda':sol['lambda'],'n_sensores':sol['K'],**m})
resumen={}
for k in (16,32,64):
 ag={}
 for metric in ('re','rmse','cc'):
  v=[np.mean([r[metric] for r in registros if r['K']==k and r['semilla']==s]) for s in range(5)]
  if metric=='re':
   for s,val in enumerate(v): assert abs(val-e1['semillas'][str(s)][str(k)]['media'])<1e-9
   assert abs(np.mean(v)-e1[f'K{k}_media_entre_semillas'])<1e-9
  ag[metric]={'media':float(np.mean(v)),'desviacion_estandar':float(np.std(v)), 'medias_semillas':[float(x) for x in v]}
 resumen[str(k)]=ag
out={'protocolo':'media sobre pliegues equiponderados; desviación estándar poblacional entre medias de semillas','unidades':{'rmse':'mV'},'tolerancia_re':1e-9,'max_diferencia_re':max(diferencias),'registros':registros,'agregados':resumen,'duracion_s':time.perf_counter()-t}
with dest.open('x') as f: json.dump(out,f,indent=2,ensure_ascii=False,allow_nan=False);f.write('\n')
print(json.dumps({'agregados':resumen,'max_diferencia_re':max(diferencias),'duracion_s':out['duracion_s']},ensure_ascii=False))
