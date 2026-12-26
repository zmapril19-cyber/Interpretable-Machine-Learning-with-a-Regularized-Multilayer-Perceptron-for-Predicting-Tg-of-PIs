"""Features of a two-site repeat graph. No fitted quantities or temperature data are used here."""
from dataset import *
import base64
from collections import Counter,deque
def distances(g,s):
 d=[999]*len(g);d[s]=0;q=deque([s])
 while q:
  i=q.popleft()
  for j in g[i]:
   if d[j]>d[i]+1:d[j]=d[i]+1;q.append(j)
 return d
def centerid(s):return hashlib.blake2s(repr(s).encode(),digest_size=10).hexdigest()
def build(t):
 a=t['a'];z=[r[0] for r in a];h=[r[1]for r in a];ar=[r[2]for r in a];at=[i for i in range(len(z))if z[i]]
 adj=[{}for _ in a]
 for i,j,w in t['b']:adj[i][j]=adj[j][i]=w
 n=len(at)
 ends=[i for i,v in enumerate(z)if not v]
 u,v=sorted([next(iter(adj[j])) for j in ends],key=lambda i:z[i],reverse=True)
 assert z[u]==7 and z[v]==6
 for i in ends:adj[next(iter(adj[i]))].pop(i);adj[i].clear()
 d=distances(adj,u);e=distances(adj,v);L=d[v]
 path=set(i for i in at if d[i]+e[i]==L)
 ring=Counter();cyc=set()
 for rr in t['rings']:
  ring.update(rr)
  for i,j in zip(rr,rr[1:]+rr[:1]):cyc.add((i,j));cyc.add((j,i))
 adj[u][v]=adj[v][u]=1
 degree=[len(r)for r in adj]
 label=[(zz,ar[i],h[i],degree[i],min(ring[i],2)) for i,zz in enumerate(z)]
 counts=Counter();aux=Counter()
 def imide(i):
  return z[i]==7 and sum(z[j]==6 and any(z[k]==8 and w==2 for k,w in adj[j].items())for j in adj[i])>=2
 im=set(i for i in at if imide(i))
 imedges={tuple(sorted((i,j))) for i in im for j in adj[i] if (i,j)not in cyc}
 def ortho(i,j):
  return sum(degree[k]>2 and (k,i)in cyc for k in adj[i]if k!=j)
 def heavy(i,j):return sum(z[k]!=1 and degree[k]>1 for k in adj[i]if k!=j)
 def orient(i,j):
  if i in im:return 'I'
  if z[i]==6 and ar[i]:return 'A'
  if z[i]==6 and any(o==2 for o in adj[i].values()):return 'K'
  if z[i]==6:return 'C'+str(h[i])
  return str(z[i])
 bondcode={}
 for i in at:
  for j,w in adj[i].items():
   if i>=j:continue
   if (i,j)in cyc or w!=1:continue
   if min(degree[i],degree[j])<2:continue
   key='-'.join(sorted([orient(i,j),orient(j,i)]))
   c=ortho(i,j)+ortho(j,i)
   where='main'if i in path and j in path else 'side'
   counts['hinges']+=1;counts[where+'_hinges']+=1;counts[where+'_'+key]+=1
   counts[where+'_ortho']+=c
   counts[where+'_blocked']+=int(c>0)
   counts[where+'_free']+=int(c==0)
   if key=='A-I':
    counts['imide_ortho']+=c
    counts['imide_open']+=int(c==0)
   if where=='main':
    if key in ('8-A','A-A','A-I'):counts['main_simple']+=1
    if 'C2'in key:counts['methylene_link']+=1
    counts['mobility']+=1./(1+c)
    counts['link_bulk']+=heavy(i,j)+heavy(j,i)
   bondcode[i,j]=bondcode[j,i]=(key,c,where)
   aux[('hinge',key,min(c,3),where)]+=1
 for i in at:
  if i not in path:continue
  counts['path_size']+=1;counts['path_arom']+=ar[i]
  counts['path_ring']+=int(ring[i]>0)
  counts['path_fused']+=int(ring[i]>1)
  counts['path_donor']+=int(z[i] in [7,8]and h[i]>0)
  counts['backbone_'+str(z[i])]+=1
  if not ar[i] and not ring[i]:counts['path_chain']+=1
  if z[i]==6 and not ar[i] and not ring[i] and degree[i]>=3:counts['branch_center']+=1
 for rr in t['rings']:
  if len(rr)!=6 or any(z[i]!=6 or not ar[i] for i in rr):continue
  if not set(rr)&path:continue
  r=[i for i in rr if d[i]==min(d[j]for j in rr)];s=[i for i in rr if e[i]==min(e[j]for j in rr)]
  if len(r)!=1 or len(s)!=1 or r==s:continue
  i,j=r[0],s[0]
  if i not in path or j not in path:continue
  delta=abs(rr.index(i)-rr.index(j));turn=min(delta,6-delta)
  direction=('','ortho','meta','para')[turn]
  ends=tuple(sorted([tuple(sorted(orient(k,b)for k in adj[b] if k not in rr))for b in (i,j)]))
  aux[('ring',direction,ends)]+=1
  f='imide' if any(k in im for b in (i,j)for k in adj[b]) else 'other'
  counts['all_'+direction]+=1;counts[f+'_'+direction]+=1
  counts['bend']+=3-turn
  counts['rings']+=1
  if all(ring[k]==1 for k in rr):counts['simple_'+direction]+=1
  for b in [i,j]:
   for k in adj[b]:
    if k not in rr:counts[orient(k,b)+'_'+direction]+=1
 counts['num_heavy']=n;counts['path_length']=L+1;counts['side_size']=n-len(path)
 counts['aliphatic_CH2']=sum(z[i]==6 and h[i]==2 and not ring[i]for i in at)
 counts['ring_atoms']=sum(ring[i]>0 for i in at)
 counts['arom_atoms']=sum(ar[i]for i in at)
 counts['donors']=sum(z[i]in (7,8)and h[i]>0 for i in at)
 counts['imide_count']=len(im)
 counts['total_H']=sum(h);counts['total_F']=z.count(9)
 counts['pendant_methyl']=sum(z[i]==6 and h[i]==3 for i in at)
 counts['path_branch_mass']=sum(z[i] for i in at if i not in path)
 counts['intrinsic_flex']=counts['main_free']+counts['methylene_link']-.5*counts['imide_open']
 for k in list(counts):
  if k not in ('num_heavy','path_length'):
   counts[k+'_per_heavy']=counts[k]/n
   counts[k+'_per_span']=counts[k]/(L+1)
 # Circular neighborhood labels on the periodically connected graph.
 labels=[centerid(x)for x in label];wl=Counter();pathwl=Counter();base=Counter();far=Counter()
 for rad in range(6):
  for i in at:
   k=(rad,labels[i])
   if rad<=2:base[k]+=1
   if rad<=4:wl[k]+=1
   if rad>=3:far[k]+=1
   pathwl[(rad,i in path,labels[i])]+=1
  if rad<5:labels=[centerid((labels[i],sorted((w,labels[j])for j,w in nb.items()))) for i,nb in enumerate(adj)]
 # Ring-cut graph distances and local atom types do not use any temperature or source labels.
 ap=Counter();mp=Counter();mono=Counter();segments=[]
 for i in at:
  dist=distances(adj,i)
  for j in at:
   if i>=j:continue
   s=tuple(sorted((label[i],label[j])))
   ap[s,dist[j]]+=1
   if i in path and j in path:mp[s,dist[j]]+=1
 for i,j in imedges:adj[i].pop(j);adj[j].pop(i)
 unseen=set(at)
 while unseen:
  i=min(unseen);dist=distances(adj,i);piece=[j for j in at if dist[j]<999];unseen.difference_update(piece)
  part='di' if any(j in im for j in piece)else 'am'
  segments.append((part,piece))
  for j in piece:
   mono[(part,label[j])]+=1
   if j in path:counts[part+'_span']+=1
  counts[part+'_size']+=len(piece)
  counts[part+'_arom']+=sum(ar[i]for i in piece)
  counts[part+'_links']+=sum((i,j)in bondcode for i in piece for j in adj[i]if j>i)
  counts[part+'_density']=counts[part+'_links']/len(piece)
  counts[part+'_arom_frac']=counts[part+'_arom']/len(piece)
  counts[part+'_span_frac']=counts[part+'_span']/len(piece)
  tok={i:centerid(label[i])for i in piece}
  for rad in range(5):
   tok={i:centerid((tok[i],sorted((w,tok[j]) for j,w in adj[i].items()))) for i in piece}
   for h0 in tok.values():mono[part,rad,h0]+=1
  mono[part,'unit',centerid(sorted(tok.values()))]+=5
 counts['segment_count']=len(segments)
 return counts,dict(wl=wl,pathwl=pathwl,base=base,far=far,ap=ap,mp=mp,mono=mono,aux=aux)
def build_all(rows,key):
 g=load(tmp/(key+'_graphs.json'))
 assert [r['id']for r in g]==[r['source_id']for r in rows]
 records=[build(r)for r in g];meta=[a for a,b in records];fp=[b for a,b in records]
 cols=sorted(set().union(*[set(a)for a in meta]))
 put(tmp/(key+'_chem.csv'),[dict(source_id=r['id'],**{k:c[k] for k in cols})for r,c in zip(g,meta)])
 print('graph variables',len(cols),'segments',Counter(c['segment_count']for c in meta),flush=True)
 return g,meta,fp
if __name__=='__main__':build_all(rows,'dev')

