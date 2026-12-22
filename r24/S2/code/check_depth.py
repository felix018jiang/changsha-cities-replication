"""Verify the first feasible reviewed set along each ordering against source profiles.
Rebuild the order, check its witness, and bound all shorter prefixes independently.
"""
from common import *
from check_settlement import check,ids
from check_portable import verify,close
from independent_bound import one
from scipy.sparse import load_npz,vstack,csr_matrix
from time import monotonic
import sys

def run(city):
 local=city=='Circles'
 report=read(city+'_depth',dtype={'selection':str,'order_code':str})
 assert report.city.eq(city).all() and not report.duplicated(['rep','goal','menu']).any()
 audit=[];start=monotonic()
 lookup={(v.rep,v.goal,v.menu):v for v in report.itertuples()}
 if local:
  ref=read('withdrawal_cases').set_index(['rep','promise','menu'])
  links=read('registry_720',OLD/'data',keep_default_na=False,dtype={'air':str})
  edge=[(i,j) for i,l in enumerate(links.air) for j in ids(l)]
  J=csr_matrix((np.ones(len(edge)),tuple(zip(*edge))),shape=(len(links),566))
  groups={'G':[set(ids(t)) for t in read('buffers_720',OLD/'data',keep_default_na=False,dtype={'candidates':str}).candidates]}
 else:
  gain=read(city+'_first_gain').query("promise=='rural'").set_index(['rep','menu'])
  ref=read(city+'_rural_controls').query('floor_fraction==.5 and total_fraction==.9').set_index(['rep','menu'])
  root=V/'profiles' if (V/'profiles').exists() else D/'profiles'
  J=load_npz(root/(city+'_rural_air.npz'))
  groups={}
  with np.load(root/(city+'_rural.npz')) as f:
   for k in ['G','buffer','locality']:
    ix=f['offset_'+k];c=f['groups_'+k]
    groups[k]=[set(c[l:h]) for l,h in zip(ix[:-1],ix[1:])]
 def step(i,A,W,menus,T,r,B,group):
  Q=len(menus['addresses' if local else 'D'])
  U=menus['open' if local else 'O']
  n=len(U)
  goals={}
  if local:
   if r>1.e-7:
    assert ref.loc[(i,'two','open')].feasible
    goals['two']=B
    if ref.loc[(i,'rural','open')].feasible:goals['rural']=B
   score=J.T@W[:,-1]
  else:
   if pd.notna(gain.loc[i,'O'].joint_n):
    goals['presence']=max(B,int(gain.loc[i,'O'].joint_n))
   if r>1.e-7 and ref.loc[i,'O'].three:goals['rural']=B
   value=J.T@group;score=value[:,-3:].sum(1)
  if not goals:return
  order=sorted(U,key=lambda j:(-score[j],j))
  assert set(order[:Q])==menus['addresses' if local else 'D']
  if not local:
   district_count=value.shape[1]-3
   nominees=[sorted([j for j in U if value[j,h]>0],key=lambda j:(-value[j,h],j)) for h in range(district_count)]
   def nominate(budget):
    x,y=divmod(budget,district_count)
    chosen={j for h,seq in enumerate(nominees) for j in seq[:x+int(h<y)]}
    return chosen|set([j for j in order if j not in chosen][:budget-len(chosen)])
  for goal,K in goals.items():
   req=np.r_[W.sum(0)[:-1]*r/100,T]
   if goal=='two':req[-2]=0.
   rows=A;weights=W;target=req
   if goal=='presence':
    flags=(A.T@W[:,:-1])>0
    rows=vstack([A,csr_matrix(flags.T.astype(float))],format='csr')
    weights=np.zeros((rows.shape[0],3))
    weights[:len(W),0]=W[:,-1];weights[len(W):,1]=1.
    weights[:,2]=weights.sum(1)
    target=np.array([T,flags.shape[1],0.])
   for key in ['D',*groups]+([] if local else ['N']):
    h=lookup[i,goal,key]
    name=({'G':'grouped','D':'addresses'}[key] if local else key)
    seq=ids(h.order_code)
    assert len(seq)==n==h.pool and set(seq)==U
    assert 1<=h.bound<=h.first<=n
    assert h.original_reviews==Q and h.at_original==(h.first<=Q)
    assert h.original_openings==B and h.openings==K and h.increase==K-B
    close(h.share,100*h.first/n);close(h.target,T);close(h.rate,0 if goal=='presence' else r)
    if key=='D':assert tuple(order)==seq
    elif key=='N':
     # Each quota is recomputed from scratch. Every prefix must have the correct membership.
     for b in range(1,n+1):assert nominate(b)==set(seq[:b])
    else:
     priority=sorted([(-max(score[j] for j in g&U),p,g&U) for p,g in enumerate(groups[key]) if g&U])
     used=set();reviewed=[]
     for _,p,part in priority:
      reviewed.extend(sorted(part-used,key=lambda j:(-score[j],j)))
      used.update(part)
     tail=[j for j in order if j not in used]
     assert len(tail)==h.tail and seq==tuple(reviewed+tail)
     if tail:assert W[A[:,tail].getnnz(axis=1)>0].sum()==0
    assert set(seq[:Q])==menus[name]
    if local:assert ref.loc[(i,goal,name)].feasible==h.at_original
    elif goal=='rural':assert h.at_original==bool(ref.loc[i,name].three)
    elif key in ('G','D','N'):
     assert h.at_original==bool(gain.loc[i,key].joint_n<=K)
    selected=ids(h.selection)
    assert len(selected)<=K and set(selected)<=set(seq[:h.first]) and seq[h.first-1] in selected
    union=A[:,list(selected)].getnnz(axis=1)>0
    benefit=W[union].sum(0)
    assert benefit[-1]+2.e-5>=T
    if goal=='presence':assert (benefit[:-1]>0).all()
    else:assert (benefit+2.e-5>=req).all()
    test,limit=one(rows,seq[:h.first-1],weights,target,K)
    audit.append(dict(city=city,rep=i,goal=goal,menu=key,first=h.first,used=len(selected),
       total=benefit[-1],district=100*min(benefit[:-2]/W.sum(0)[:-2]),rural=100*benefit[-2]/W[:, -2].sum(),
       check=test,upper=limit))
  if i%25==0:print(city,i,len(audit),round(monotonic()-start,1))
 if local:
  def collect(i,pool,menus,A,ind,home,p,den,rural,quota,T,r,actual):
   W=np.c_[np.eye(7)[home]*(p*ind)[:,None],rural*ind,p*ind]
   step(i,A,W,menus,T,r,46,None)
  check(collect)
 else:
  def collect(i,menus,A,mass,den,t,B,from_set,attained):
   W=np.c_[mass[:,:-3],mass[:,-3],mass[:,-3:].sum(1)]
   step(i,A,W,menus,t.total_required,t.rate_required,B,mass)
  verify(city,'rural',callback=collect)
 assert len(audit)==len(report)
 proof=pd.DataFrame(audit)
 save(proof,city+'_depth_audit')
 print(city,proof.check.value_counts().to_dict(),round(monotonic()-start,1))
if __name__=='__main__':
 for city in sys.argv[1:] or ['Circles',*META]:run(city)
