"""Recalculate all scores. No fitting, selection or early stopping."""
from common import *
def score():
 test=read(D/'test.csv');prev=read(D/'previous_test.csv');t=read(O/'all_frozen.csv')
 assert len(test)==len(prev)==len(t)==len(set(r['source_id'] for r in test))==240
 plan=load(O/'locked.json');cols=['multi_panel','posthoc_view092_45','XGBoost','CNN','SVM','RF']
 combined=[]
 for a,p,c in zip(test,prev,t):
  assert a['source_id']==p['source_id']==c['source_id'] and float(p['Tg_K'])==float(a['Tg_K'])
  combined.append(dict(ID=p['ID'],Tg_K=p['Tg_K'],**c,**{k:p[k] for k in cols}))
 put(O/'test_predictions.csv',combined)
 def values(k):return np.array([float(row[k]) for row in combined])
 yt=values('Tg_K');summary=[]
 for k,z in plan.items():
  val=read(O/(k+'_validation.csv'))
  v=metrics(np.array([float(a['Tg_K'])for a in val]),np.array([float(a['prediction_K'])for a in val]))
  assert abs(v['R2']-z['validation']['R2'])<1e-10
  summary.append(dict(sample='validation',model=k,**v))
 pair=load(O/'pair_lock.json')['choices']
 a=np.load(O/'pair_validation.npy')[pair['selected']].mean(0)
 m=read(O/'mlp_validation.csv');p=np.array([float(r['prediction_K']) for r in m])
 v=np.array([float(r['Tg_K']) for r in m])
 w=pair['combination']['pair_fraction'];pr=p*(1-w)+w*a
 assert np.isclose(metrics(v,pr)['R2'],pair['combination']['R2'])
 plan['pair_blend']={}
 put(O/'pair_blend_validation.csv',[dict(source_id=r['source_id'],Tg_K=r['Tg_K'],prediction_K=z)for r,z in zip(m,pr)])
 summary.append(dict(sample='validation',model='pair_blend',**metrics(v,pr)))
 for k in list(plan)+cols:
  row=dict(sample='test',model=k,**metrics(yt,values(k)))
  assert np.isclose(row['R2'],1-row['RMSE_K']**2/np.var(yt))
  summary.append(row)
  print(k,*[round(row[j],6) for j in ['R2','RMSE_K','MAE_K']])
 put(O/'scores.csv',summary)
 refs,idx=np.unique([r['reference'] for r in test],return_inverse=True)
 rng=np.random.default_rng(412)
 w=rng.multinomial(len(refs),np.ones(len(refs))/len(refs),size=5000)[:,idx]
 den=w@(yt*yt)-(w@yt)**2/w.sum(1)
 assert den.min()>0
 def sse(k):return (yt-values(k))**2
 boot=[]
 for k in plan:
  for ref in ['multi_panel','XGBoost']:
   gain=sse(ref)-sse(k)
   lo,hi=np.quantile((w@gain)/den,[.025,.975])
   boot.append(dict(model=k,reference=ref,n_reference_groups=len(refs),delta_R2=gain.mean()/yt.var(),lo95=lo,hi95=hi))
 put(O/'paired_bootstrap.csv',boot)
 print('n references, missing, RMSE target',len(refs),sum(not r['reference'] for r in test),yt.std()*.3)
if __name__=='__main__':score()

