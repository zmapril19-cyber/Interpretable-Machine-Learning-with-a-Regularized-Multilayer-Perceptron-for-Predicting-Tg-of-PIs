"""Data, fixed design and NumPy inference. The development partition is fixed in study.py."""
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']: os.environ[k]='1'
os.environ['MKL_THREADING_LAYER']='SEQUENTIAL'
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
from pathlib import Path
import math,json,csv,hashlib,time,sys
import numpy as np
R=Path(__file__).resolve().parent
D=R/'data';O=R/'results';M=R/'models';B=R/'baseline'
def load(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
def read(p):
 with p.open(encoding='utf-8-sig',newline='')as f:return list(csv.DictReader(f))
def put(p,a):
 with p.open('w',encoding='utf-8-sig',newline='')as f:
  w=csv.DictWriter(f,a[0].keys());w.writeheader();w.writerows(a)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
arch={'A':[20,64,128,64,1]}
def params(a):return sum((x+1)*y for x,y in zip(arch[a],arch[a][1:]))
def xy(rows,names):
 x=np.array([[float(r[f]) for f in names] for r in rows])
 assert len(names)==20 and np.isfinite(x).all()
 if 'Ipc' not in names:return x
 i=names.index('Ipc');assert (x[:,i]>=0).all();x[:,i]=np.log1p(x[:,i])
 return x
def transform(x,p):
 z=(x-p['mean'])/p['scale']
 if p['mode']=='asinh':z=(np.arcsinh(z*p.get('a',1.))-p['offset'])/p['spread']
 if p['mode']=='rank':
  a=np.stack([np.interp(x[:,j],q[0],q[1]) for j,q in enumerate(p['maps'])],1)
  z=(1.-p['mix'])*np.arcsinh(z)+p['mix']*a
  z=(z-p['offset'])/p['spread']
 return z
def prep(x,y,mode):
 z=dict(mode=mode,mean=x.mean(0).tolist(),scale=np.maximum(x.std(0),1e-8).tolist(),ymean=float(y.mean()),ysd=float(y.std()))
 if mode.startswith('asinh'):
  z.update(mode='asinh',a=float(mode[5:] or 1))
  a=np.arcsinh(z['a']*(x-z['mean'])/z['scale']);z.update(offset=a.mean(0).tolist(),spread=np.maximum(a.std(0),1.e-8).tolist())
 if mode.startswith('rank'):
  maps=[];mix=float(mode[4:]);a=[]
  for v in x.T:
   u,t=np.unique(v,return_counts=True);rank=(t.cumsum()-.5*t)/len(x)
   d=np.log(rank/(1.-rank))*.55
   maps.append([u.tolist(),d.tolist()]);a.append(np.interp(v,u,d))
  xx=(1.-mix)*np.arcsinh((x-z['mean'])/z['scale'])+mix*np.array(a).T
  z.update(mode='rank',maps=maps,mix=mix,offset=xx.mean(0).tolist(),spread=np.maximum(xx.std(0),1.e-8).tolist())
 return z
def predict(x,p,w):
 z=transform(x,p)
 for k in range(4):
  z=z@w[2*k]+w[2*k+1]
  if k<3:z=np.maximum(z,0.)
 return z[:,0]*p['ysd']+p['ymean']
def load_weights(f):
 with np.load(f,allow_pickle=False)as z:return [z[f'w{k}'] for k in range(8)]
def metrics(y,p):
 e=p-y
 return dict(n=len(y),R2=float(1-e@e/((y-y.mean())@(y-y.mean()))),RMSE_K=float(np.sqrt(np.mean(e*e))),MAE_K=float(np.mean(abs(e))),bias_K=float(e.mean()))

settings=[]
