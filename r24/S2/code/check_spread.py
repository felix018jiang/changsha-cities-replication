"""Verify the coverage premium for permitting rural gains in fewer districts.
Six auxiliary demands determine the count of areas with any rural beneficiary.
"""
from common import *
from check_settlement import check,ids
from check_portable import close
from independent_bound import one
from scipy.sparse import csr_matrix,vstack
from time import monotonic

def verify():
 maximum=read('spread_optima',dtype={'selection':str})
 details=read('spread_districts').set_index(['rep','k','district'])
 names=read('targets',OLD/'data').district.tolist()
 allowed=read('Circles_internal_cases').query("aggregate_test and menu=='O'").set_index('rep')
 assert len(maximum)*7==len(details) and details.index.is_unique and not maximum.duplicated(['rep','k']).any()
 checked=[];begin=monotonic()
 def visit(rep,pool,lists,A,ind,home,p,den,rural,quota,T,floor,actual):
  group=maximum[maximum.rep==rep].sort_values('k')
  if rep not in allowed.index:
   assert group.empty
   return
  lo=allowed.loc[rep,'least'];hi=allowed.loc[rep,'most']
  assert set(group.k)==set(range(0 if lo==1 else 1,int(hi)+1))
  first=group.loc[group.k==1,'total'].item()
  masks=np.eye(7)[home]
  served=p*ind;v=rural*ind
  U=v[:,None]*masks
  active=U.sum(0)>0;regional=U[:,active]
  W=np.c_[served[:,None]*masks,v,served]
  assert active.sum()==6
  req=np.r_[den*floor/100,v.sum()*floor/100]
  touched=(A.T@regional)>0
  more=vstack([A,csr_matrix(touched.T.astype(float))],format='csr')
  # Dummy last column keeps all real and auxiliary rows in one(), then
  # drops out because its requirement is zero.
  weights=np.zeros((len(p)+6,W.shape[1]+2))
  weights[:len(p),:-2]=W;weights[len(p):,-2]=1.
  weights[:,-1]=weights.sum(1)
  last=np.inf
  for row in group.itertuples():
   k=row.k;addr=ids(row.selection)
   assert len(addr)==row.sites<=46
   hit,total,rate=actual(row.selection,lists['open'])
   part=regional[hit].sum(0);count=(part>0).sum()
   assert count==row.n and (count>=k if k else count==1)
   close(T,row.benchmark);close(row.claim,floor)
   close(first-total,row.difference);close(row.share,100*(first-total)/first)
   close(total,row.total);close(total,row.upper);close(part.sum(),row.rural);close(req[-1],row.rural_target)
   assert total>=T-2.e-5 and part.sum()>=req[-1]-2.e-5
   for j,name in enumerate(names):
    q=details.loc[rep,k,name]
    mask=home==j
    age=v[mask].sum();gain=v[mask&hit].sum()
    close(q.priority,den[j]);close(q.rural,age)
    close(q.served_rural,gain);close(q.served,p[mask&hit].sum())
    close(q.rate,100*q.served/den[j]);close(q.rural_rate,100*gain/age if age>0 else np.nan)
   steps=[]
   if k and abs(total-last)<2.e-5:
    steps.append('prior upper bound')
   elif k:
    val=np.r_[req,total+.0001,k,0.]
    steps.append(one(more,lists['open'],weights,val,46)[0])
   else:
    for j in range(6):
     forbidden=np.delete(touched,j,axis=1).any(axis=1)
     available=lists['open']-set(np.flatnonzero(forbidden))
     steps.append(one(A,available,W,np.r_[req,total+.0001],46)[0])
   if k:last=total
   checked.append(dict(rep=rep,k=k,proof=' | '.join(steps),subtests=len(steps)))
  if rep%10==0:print(rep,len(checked),round(monotonic()-begin,2))
 check(visit)
 assert len(checked)==len(maximum) and set(allowed.index)==set(maximum.rep)
 z=pd.DataFrame(checked)
 save(z,'spread_checks')
 print(len(checked),'optimal selections verified',z.subtests.sum(),'upper bounds')
if __name__=='__main__':verify()
