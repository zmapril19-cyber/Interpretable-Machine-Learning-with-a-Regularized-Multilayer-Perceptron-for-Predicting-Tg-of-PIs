"""Check all archived predictions, quantify large residuals without removing them."""
from pair_infer import pair
from common import *
def run():
 a=read(O/'test_predictions.csv');m=read(D/'test.csv');tr=read(D/'development.csv')
 prev=read(D/'previous_test.csv');ex=read(D/'test_features.csv');anchors=load(D/'anchors.json')
 assert len(set(r['source_id']for r in tr+m))==len(set(r['repeat_SMILES'] for r in tr+m))==1200
 assert [r['source_id']for r in a]==[r['source_id']for r in m]==[r['source_id']for r in ex]
 assert all(r[k]==s[k]for r,s in zip(a,prev)for k in ['ID','source_id','Tg_K','XGBoost','CNN','SVM','RF','multi_panel'])
 b=pair(ex,anchors);score=read(O/'scores.csv')
 keys=['multi_panel','common20','mlp','pair_blend','hybrid']
 for k in keys[1:]:
  assert max(abs(float(i[k])-float(j[k]))for i,j in zip(a,b))<1.e-6
 def num(k):return np.array([float(x[k])for x in a])
 yt=num('Tg_K');er={k:num(k)-yt for k in keys}
 seen=set(r['reference']for r in tr);goal=yt.std()*.3
 groups=[];report=[]
 for k in keys:
  v=er[k]**2
  report.append(dict(model=k,top10_share=sum(sorted(v)[-10:])/v.sum(),target_RMSE_K=goal,required_SSE_reduction=1.-goal**2/v.mean()))
  for status in [True,False]:
   idx=[i for i,r in enumerate(m)if (r['reference']in seen)==status]
   groups.append(dict(model=k,reference_in_development=status,**metrics(yt[idx],num(k)[idx])))
  rr=next(r for r in score if r['sample']=='test'and r['model']==k)
  for metric,val1 in metrics(yt,num(k)).items():assert abs(val1-float(rr[metric]))<1.e-8
 put(O/'gap_analysis.csv',report);put(O/'reference_groups.csv',groups)
 checklist=[]
 for j in np.argsort(-abs(er['pair_blend'])):
  u=anchors['indices'][j][0];s=tr[u]
  checklist.append(dict(source_id=m[j]['source_id'],Tg_K=yt[j],**{k+'_error_K':er[k][j]for k in keys},
     closest_development_ID=s['source_id'],closest_Tg_K=s['Tg_K'],reference=m[j]['reference'],repeat_SMILES=m[j]['repeat_SMILES']))
 put(O/'residuals.csv',checklist)
 print('Reproduced all predictions for 240 structures. RMSE at R2=0.91:',goal)
if __name__=='__main__':run()
