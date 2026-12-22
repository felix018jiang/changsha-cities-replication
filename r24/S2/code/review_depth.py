"""Minimum number of distinct addresses reached down each given ranking.
Keep city goals and opening limits constant between rankings in the same comparison.
"""
from common import *
from check_settlement import check,ids
from check_portable import verify
from rural_first import solution
from scipy.sparse import csr_matrix,load_npz
from time import monotonic
import sys
def historical():
 d=OLD/'data'
 a=read('registry_720',d,dtype={'air':str},keep_default_na=False)
 links=list(map(ids,a.air))
 J=csr_matrix((np.ones(sum(map(len,links))),np.concatenate(links).astype(int),np.r_[0,np.cumsum(list(map(len,links)))]),shape=(len(a),566))
 groups=list(map(ids,read('buffers_720',d,dtype={'candidates':str},keep_default_na=False).candidates))
 return J,{'G':groups}
def municipal(city):
 root=V/'profiles' if (V/'profiles').exists() else D/'profiles'
 name=city+'_rural'
 maps={}
 with np.load(root/(name+'.npz')) as z:
  for k in ['G','buffer','locality']:
   p=z['offset_'+k];j=z['groups_'+k]
   maps[k]=[j[a:b] for a,b in zip(p,p[1:])]
 return load_npz(root/(name+'_air.npz')),maps
def orders(scores,eligible,blocks,local=None):
 C=np.array(sorted(eligible),int);n=len(C)
 individual=C[np.argsort(-scores[C],kind='stable')]
 positions=np.full(len(scores),n+1,int)
 positions[individual]=np.arange(n)
 yield 'D',individual,0
 for key,groups in blocks.items():
  rank=np.full(len(scores),len(groups),int)
  score=np.full(len(groups),-1.)
  for j,g in enumerate(groups):
   cand=np.array(g,dtype=int)
   cand=cand[positions[cand]<n]
   if len(cand):score[j]=np.max(scores[cand])
  for j,g in enumerate(np.argsort(-score,kind='stable')):
   if score[g]<0:break
   block=np.asarray(groups[g],int)
   rank[block]=np.minimum(rank[block],j)
  yield key,individual[np.argsort(rank[individual],kind='stable')],int((rank[individual]==len(groups)).sum())
 if local is None:return
 q=local[C];p=np.argsort(-q,axis=0,kind='stable')
 d=local.shape[1]
 used=set();take=[];extra=0
 for j in range(len(C)):
  h=j%d;here=C[p[j//d,h]]
  if local[here,h]>0 and here not in used:add=here
  else:
   while individual[extra] in used:extra+=1
   add=individual[extra]
  used.add(add);take.append(add)
 yield 'N',np.array(take,int),0
def depth(A,W,demand,flags,K,order):
 # Earliest review to cover each origin and a separate upper bound ignoring overlaps.
 q=A[:,order].tocoo();n=len(order)
 initial=np.full(q.shape[0],n,int)
 np.minimum.at(initial,q.row,q.col)
 gains=np.zeros((n+1,W.shape[1]),float)
 np.add.at(gains,initial,W)
 ok=(np.cumsum(gains,axis=0)[:n]+2.e-5>=demand).all(1)
 if flags.shape[1]:ok&=np.maximum.accumulate(flags[order],axis=0).all(1)
 net=(q.T@W)[:,-1]
 from heapq import heappush,heapreplace
 heap=[];bound=0.
 for j,s in enumerate(net):
  if len(heap)<K:heappush(heap,s);bound+=s
  elif heap[0]<s:bound+=s-heapreplace(heap,s)
  if bound+2.e-5<demand[-1]:ok[j]=False
 assert ok[-1]
 low=int(np.argmax(ok));start=low+1
 high=n
 selected=None;trials=0
 # A list must pass a direct feasibility test and the preceding one must fail.
 while high>low:
  pivot=(high+low+1)//2 if high>low+1 else high
  js=solution(A,order[:pivot],W,demand,flags,K);trials+=1
  if js is None:
   low=pivot
   if high==low:raise RuntimeError('Reference pool failed')
  else:
   high=1+int(np.flatnonzero(np.isin(order,js))[-1])
   selected=js
  if high==low+1 and selected is not None:break
 assert high==low+1 and selected is not None
 return high,start,selected,trials
def run(city):
 rows=[];t0=monotonic()
 local=city=='Circles'
 J,groups=historical() if local else municipal(city)
 if local:
  base=read('smod_joint').query("menu=='open'").set_index('rep')
  records=read('withdrawal_cases').query('positive').set_index(['rep','menu','promise'])
 else:
  base=read(city+'_first_gain').query("promise=='rural'").set_index(['rep','menu'])
  records=read(city+'_transfer_losses').query("standard=='rural_half'").set_index(['rep','menu'])
 def work(i,A,W,menus,T,r,B,group):
  candidates=menus['open' if local else 'O']
  old=menus['addresses' if local else 'D']
  targets=[]
  if local:
   if r<1.e-7:return
   assert base.loc[i].original
   targets.append(('two',B))
   if base.loc[i].extra_possible:targets.append(('rural',B))
  else:
   q=base.loc[i,'O'];assert abs(q.target-T)<.0001
   if not pd.isna(q.joint_n):targets.append(('presence',max(B,int(q.joint_n))))
   if r>1e-7 and records.loc[i,'O'].initial:targets.append(('rural',B))
  if not targets:return
  values=J.T@W[:,-1] if local else (J.T@group)[:,-3:].sum(1)
  districts=None if local else J.T@group[:,:-3]
  flags=(A.T@W[:,:-1])>0
  a=A[W[:,-1]>0];w=W[W[:,-1]>0]
  for menu,order,tail in orders(values,candidates,groups,districts):
   assert set(order)==candidates and len(order)==len(candidates)
   if tail:assert not flags[order[-tail:]].any()
   if local or menu in menus:
    name=({'D':'addresses','G':'grouped'}[menu] if local else menu)
    assert set(order[:len(old)])==menus[name]
   for goal,K in targets:
    req=np.r_[W.sum(0)[:-1]*r/100,T]
    more=flags[:,:0]
    if goal=='presence':req[:-1]=0;more=flags
    if goal=='two':req[-2]=0
    best,lower,js,tries=depth(a,w,req,more,K,order)
    rows.append(dict(city=city,rep=i,goal=goal,menu=menu,pool=len(order),tail=tail,original_reviews=len(old),
      original_openings=B,openings=K,increase=K-B,target=T,rate=r if goal!='presence' else 0,
      first=best,share=100*best/len(order),at_original=bool(best<=len(old)),bound=lower,trials=tries,
      selection=' '.join(map(str,js)),order_code=' '.join(map(str,order))))
  if i%10==0:print(city,i,len(rows),round(monotonic()-t0,1))
 if local:
  def visit(i,pool,lists,A,ind,home,p,den,rural,quota,T,floor,actual):
   W=np.c_[np.eye(7)[home]*(p*ind)[:,None],rural*ind,p*ind]
   work(i,A,W,lists,T,floor,46,None)
  check(visit)
 else:
  def visit(i,lists,A,mass,den,t,B,output,attained):
   W=np.c_[mass[:,:-3],mass[:,-3],mass[:,-3:].sum(1)]
   work(i,A,W,lists,t.total_required,t.rate_required,B,mass)
  verify(city,'rural',callback=visit)
 frame=pd.DataFrame(rows)
 assert len(frame)>0
 save(frame,city+'_depth')
 print(frame.groupby(['goal','menu'])['first'].agg(['size','min','median','max']).to_string(),round(monotonic()-t0,1))
if __name__=='__main__':
 for city in sys.argv[1:] or ['Circles',*META]:run(city)
