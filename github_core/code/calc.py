"""Compute candidate descriptors on uniform hydrogen-capped units.
RDKit JS graph + NumPy implementations. Parameter attribution in RDKit_LICENSE.md.
Designed for neutral closed-shell molecules with elements and types given below.
"""
from common import *
from collections import Counter
features='BCUT2D_MWHI BCUT2D_CHGLO BalabanJ Chi3v HallKierAlpha Ipc Kappa1 PEOE_VSA1 PEOE_VSA2 PEOE_VSA3 PEOE_VSA8 SlogP_VSA4 EState_VSA9 VSA_EState6 FractionCSP3 NumAliphaticRings NumHAcceptors NumRotatableBonds Carbonyl_O_noCOO Amides'.split()
# mass, covalent radius for Labute surface, principal shell, outer-shell electrons
at={6:(12.011,.77,2,4),7:(14.007,.7,2,5),8:(15.999,.66,2,6),9:(18.998,.611,2,7),
14:(28.086,.937,3,4),15:(30.974,.89,3,5),16:(32.067,1.04,3,6),17:(35.453,.997,3,7),35:(79.904,1.167,4,7)}
par={(6,3):(7.98,9.18,1.88),(6,2):(8.79,9.32,1.51),(6,1):(10.39,9.45,.73),
(7,3):(11.54,10.82,1.36),(7,2):(12.87,11.15,.85),(7,1):(15.68,11.7,-.27),
(8,3):(14.18,12.92,1.39),(8,2):(17.07,13.79,.47),(9,3):(14.66,13.85,2.31),
(17,3):(11.,9.69,1.35),(35,3):(10.08,8.47,1.16),(16,3):(10.14,9.13,1.38),
(16,2):(10.88,9.49,1.33),(15,3):(8.90,8.24,.96),(14,3):(7.3,6.567,.657)}
def calc(g):
 z,h,hy,lp=np.array(g['atoms']).T
 n=len(z)
 a,b,c=np.array([par[x] for x in zip(z,hy)]).T
 mass,r,shell,outer=np.array([at[x] for x in z]).T
 u,v,bo=np.array(g['bonds']).T
 u=u.astype(int);v=v.astype(int)
 i=np.r_[u,v];j=np.r_[v,u]
 ion=a+b+c
 charge=np.zeros(n);qh=np.zeros(n)
 for k in range(1,13):
  energy=a+charge*(b+c*charge)
  delta=energy[v]-energy[u]
  q=delta/np.where(delta<0,ion[v],ion[u])
  dh=7.17+qh*(6.24-.56*qh)-energy
  qhyd=dh/np.where(dh<0,20.02,ion)
  charge+=(np.bincount(i,np.r_[q,-q],minlength=n)+h*qhyd)*2.**-k
  qh-=qhyd*2.**-k
 assert abs(charge.sum()+h@qh)<1e-8
 # Surface contributions (Labute)
 dist=r[u]+r[v]-np.array([{1:0.,1.5:.1,2:.2,3:.3}[x] for x in bo])
 surf=np.bincount(i,r[j]**2-(r[i]-np.tile(dist,2))**2/np.tile(dist,2),minlength=n)
 rh=.33
 surf+=rh**2-rh**2/(r+rh)
 area=np.pi*r*(4*r-surf)
 part=(r*r-r*r/(r+rh)).sum()
 total=area.sum()+(np.pi*rh*(4*rh-part) if abs(part)>1e-4 else 0.)
 assert abs(total-g['asa'])<1e-4,(total,g['asa'])
 # Weighted and unweighted shortest paths
 adj=np.zeros((n,n));adj[i,j]=1
 paths=np.full((2,n,n),np.inf)
 paths[:,np.arange(n),np.arange(n)]=0
 paths[0,i,j]=1
 paths[1,i,j]=np.tile(1/bo,2)
 for k in range(n):np.minimum(paths,paths[:,:,k,None]+paths[:,None,k,:],out=paths)
 assert np.isfinite(paths).all()
 s=paths[1].sum(axis=1)
 bal=len(v)/(len(v)-n+2)*np.sum(1/np.sqrt(s[u]*s[v]))
 es0=(1+(2/shell)**2*(outer-h))/adj.sum(axis=1)
 es=es0+((es0[:,None]-es0[None,:])/(paths[0]+1)**2).sum(axis=1)
 # BCUT (inverse square root bond-order weights)
 B=np.full((n,n),.001);B[i,j]=np.tile(bo**-.5,2)
 np.fill_diagonal(B,mass);hi=np.linalg.eigvalsh(B)[-1]
 np.fill_diagonal(B,charge);lo=np.linalg.eigvalsh(B)[0]
 # Entropy of the absolute characteristic polynomial coefficients. Order roots by magnitude.
 roots=np.linalg.eigvalsh(adj);poly=np.ones(1)
 for root in roots[np.argsort(abs(roots))]:poly=np.convolve(poly,[1.,-root])
 size=abs(poly[poly!=0]);ipc=-size@np.log2(size/size.sum())
 def vs(x,y,b):return area[(b>=x)&(b<y)].sum()
 w=g['simple']
 vals=[hi,lo,bal,*w[:2],ipc,w[2],vs(-np.inf,-.3,charge),vs(-.3,-.25,charge),vs(-.25,-.2,charge),vs(0,.05,charge),vs(0,.1,lp),vs(4.69,9.17,es),es[(area>=6)&(area<6.07)].sum(),*w[3:]]
 assert len(vals)==20 and np.isfinite(vals).all()

 out=dict(zip(features,vals))
 for tag,prop in [('MW',mass),('CHG',charge),('LOGP',lp),('MR',np.array(g['mr']))]:
  np.fill_diagonal(B,prop);eig=np.linalg.eigvalsh(B)
  out['BCUT2D_'+tag+'HI']=eig[-1];out['BCUT2D_'+tag+'LOW']=eig[0]
 for name,col,weight,edges in [('PEOE_VSA',charge,area,[-.3,-.25,-.2,-.15,-.1,-.05,0,.05,.1,.15,.2,.25,.3]),('SlogP_VSA',lp,area,[-.4,-.2,0,.1,.15,.2,.25,.3,.4,.5,.6]),('SMR_VSA',g['mr'],area,[1.29,1.82,2.24,2.45,2.75,3.05,3.63,3.8,4.0]),('EState_VSA',es,area,[-.39,.29,.717,1.165,1.54,1.807,2.05,4.69,9.17,15]),('VSA_EState',area,es,[4.78,5.,5.410,5.740,6.,6.07,6.45,7.,11.])]:
  vs=np.bincount(np.searchsorted(edges,col,side='right'),weights=weight,minlength=len(edges)+1)
  out.update({name+str(k+1):v for k,v in enumerate(vs)})
 out.update(AvgIpc=ipc/size.sum(),MaxEStateIndex=es.max(),MinEStateIndex=es.min(),MaxAbsEStateIndex=abs(es).max(),MinAbsEStateIndex=abs(es).min(),MaxPartialCharge=charge.max(),MinPartialCharge=charge.min(),MaxAbsPartialCharge=max(abs(charge.min()),abs(charge.max())),MinAbsPartialCharge=min(abs(charge.min()),abs(charge.max())),NumValenceElectrons=(outer+h).sum(),NumRadicalElectrons=0,Chi0=(adj.sum(1)**-.5).sum(),Chi1=((adj.sum(1)[u]*adj.sum(1)[v])**-.5).sum(),HeavyAtomMolWt=mass.sum())
 ds=g['ds']
 aliases={'amw':'MolWt','exactmw':'ExactMolWt','lipinskiHBA':'NOCount','lipinskiHBD':'NHOHCount','CrippenClogP':'MolLogP','CrippenMR':'MolMR','NumHBA':'NumHAcceptors','NumHBD':'NumHDonors','NumHeavyAtoms':'HeavyAtomCount','NumRings':'RingCount','tpsa':'TPSA','labuteASA':'LabuteASA','hallKierAlpha':'HallKierAlpha'}
 for key,val in ds.items():
  out[aliases.get(key,key[0].upper()+key[1:])]=val
 for ring in ('Aliphatic','Aromatic','Saturated'):out['Num'+ring+'Carbocycles']=ds['Num'+ring+'Rings']-ds['Num'+ring+'Heterocycles']
 out.update(g['fr']);out.update(g['add'])
 return out
