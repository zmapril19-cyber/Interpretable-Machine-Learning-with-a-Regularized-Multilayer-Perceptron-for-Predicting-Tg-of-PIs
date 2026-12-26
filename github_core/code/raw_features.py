"""Build inputs from repeat_SMILES and source_id. Query temperatures are never used."""
from kernels import matrix
from chemistry import build
from dataset import *
from calc import calc
from local_features import mix_defs
import subprocess
def features(query,anchors=None):
 assert len(query)>0 and len(set(t['source_id']for t in query))==len(query)
 g=graphs(query,'query')
 assert [q['id']for q in g]==[r['source_id']for r in query]
 g0=load(tmp/'dev_graphs.json') if (tmp/'dev_graphs.json').exists() else graphs(rows,'dev')
 assert [r['id']for r in g0]==ids
 joined=g0+g
 rec=[build(r)for r in joined]
 meta,f=zip(*rec)
 cal=load(M/'calibration.json')
 mix=mix_defs()
 used={k for label in cal for k in mix[label.split('_')[1]]}
 cross={}
 for k,gram in matrix((joined,meta,f)):
  if k in used:
   if (tmp/('gram_'+k+'.npy')).exists():assert np.array_equal(gram[:len(rows),:len(rows)].astype(np.float32),np.load(tmp/('gram_'+k+'.npy')))
   cross[k]=gram[len(rows):,:len(rows)].astype(np.float32).astype(float)
 aux={}
 for label,q in cal.items():
  kk=sum(w*cross[k]for k,w in mix[label.split('_')[1]].items())
  if label=='loo_global_weak' and anchors is not None:
   ix=np.argsort(-kk,axis=1)[:,:6]
   score=np.take_along_axis(kk,ix,axis=1)
   w=np.exp((score-score.max(1,keepdims=True))*11.)
   w=w/w.sum(1,keepdims=True)
   dump(anchors,dict(source_id=[r['source_id']for r in query],indices=ix.tolist(),weights=w.tolist()))
  aux[label]=kk@q['coeffs']+q['intercept']
 dump(tmp/'query_conventional.json',[dict(id=r['source_id'],unit=r['repeat_SMILES'],finite='')for r in query])
 subprocess.run(['node',str(R/'graph.cjs'),str(tmp/'query_conventional.json'),str(tmp/'query_rd.json')],check=True,stdout=subprocess.DEVNULL)
 standard=[calc(r)for r in load(tmp/'query_rd.json')]
 cols=sorted({k for v in load(O/'locked.json').values()for k in v['inputs']})
 if anchors is not None:
  cols=sorted(set(cols)|{v for q in load(O/'pair_lock.json')['selected'].values()for v in q['inputs']})
 result=[]
 for i,r in enumerate(query):
  row=dict(source_id=r['source_id'])
  for col in cols:
   row[col]=float(aux[col][i] if col in aux else meta[i+len(rows)].get(col[2:],0) if col.startswith('g_') else standard[i][col])
   assert np.isfinite(row[col])
  result.append(row)
 return result
if __name__=='__main__':
 if len(sys.argv) not in (3,4):sys.exit('python raw_features.py structures.csv features.csv [anchors.json]')
 put(Path(sys.argv[2]),features(read(Path(sys.argv[1])),Path(sys.argv[3]) if len(sys.argv)==4 else None))


