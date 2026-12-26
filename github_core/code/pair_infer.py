"""Paired MLP uses six development neighbors as references for every query."""
from dataset import *
from infer import apply
def pair(t,anchors):
 lock=load(O/'pair_lock.json');h=load(O/'pair_sha256.json');B=R/'pair_models'
 assert sha(O/'pair_lock.json')==h['lock']and sha(O/'locked.json')==lock['plan']
 for name,digest in h['models'].items():assert sha(B/name)==digest
 assert [r['source_id']for r in t]==anchors['source_id']
 ix=np.array(anchors['indices']);w=np.array(anchors['weights'])
 assert ix.shape==w.shape==(len(t),6)and np.allclose(w.sum(1),1.)
 assert ix.min()>=0 and ix.max()<len(rows)
 ref=read(D/'refit_features.csv');assert [r['source_id']for r in ref]==ids
 base=read(D/'dev_candidates.csv');assert [r['source_id']for r in base]==ids;ref=[dict(a,**b)for a,b in zip(base,ref)]
 result=apply(t);diff=[]
 for name in load(B/'index.json'):
  q=load(B/(name+'.json'));fields=q['input_order'];pr=q['descriptor_preprocessing']
  a=transform(xy(t,fields),pr);b=transform(xy(ref,fields),pr)
  x=(a[:,None,:]-b[ix]).reshape(-1,20)
  weights=load_weights(B/(name+'.npz'))
  p=dict(mode='standard',mean=0.,scale=1.,ysd=q['scale_K'],ymean=0.)
  z=.5*(predict(x,p,weights)-predict(-x,p,weights))
  diff.append(z.reshape(ix.shape))
 val=((np.mean(diff,0)+y[ix])*w).sum(1)
 frac=lock['choices']['combination']['pair_fraction']
 for i,row in enumerate(result):
  row['pair_blend']=row['mlp']*(1.-frac)+frac*val[i]
 return result
if __name__=='__main__':
 if len(sys.argv)!=4:sys.exit('python pair_infer.py features.csv anchors.json output.csv')
 put(Path(sys.argv[3]),pair(read(Path(sys.argv[1])),load(Path(sys.argv[2]))))

