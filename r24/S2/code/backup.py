"""Review the same number of venues with advance fallback plans.
A second calculation allows reopening review after a particular lost site is known.
"""
from common import *
from withdrawals import ids,encode,data,context,splits,menus,groups,BUDGET,TOL
import time
def run():
 st=time.monotonic()
 table=read('withdrawal_cases',dtype={'indispensable_ids':str}).set_index(['rep','promise','menu'])
 w=read('smod_weights',D).rural.values
 x=data()
 planned=[];proofs=[];react=[]
 for i,h in splits():
  if not i or not table.loc[(i,'two','open'),'positive']:continue
  c=context(x,h);menu=menus(c,c.cap)
  cols=np.flatnonzero(h)
  block,den=groups(c)
  use=(x.foot.getnnz(axis=1)>0)&(c.z>0)
  for tag in ['two','rural']:
   q=table.loc[(i,tag,'open')]
   T,r=q.target,q.rate
   H=block if tag=='two' else np.vstack([block,w[use]])
   D0=den if tag=='two' else np.r_[den,w[c.z>0].sum()]
   constraints=list(zip(H,D0*r/100))+[(c.w,T)]
   for k in ['grouped','addresses','nominated']:
    stats=table.loc[(i,tag,k)]
    assert not stats.feasible or q.feasible
    assert not stats.robust or q.robust
    key=dict(rep=i,promise=tag,menu=k)
    old=menu[k]
    original=set(cols[old])
    assert len(original)==c.cap
    critical=ids(stats.indispensable_ids)
    hard=ids(q.indispensable_ids)
    if stats.feasible:assert hard<=critical
    def build(exclude=None,used=()):
     admitted=np.isin(cols,list(used))
     cost=(~(old|admitted)).astype(float)*(BUDGET+1)+(~admitted).astype(float)
     ok=np.ones(len(cols),bool) if exclude is None else cols!=exclude
     sites,reach,value=c.model.solve(BUDGET,ok,floor=constraints,minimum=True,site_cost=cost)
     choice=set(cols[sites])
     assert exclude not in choice and len(choice)<=BUDGET
     gain=c.w[reach].sum();r0=(100*(H@reach.astype(float))/D0).min()
     assert gain+TOL>=T and r0+2.e-7>=r
     n=len(choice-(original|set(used)))
     assert int(value)==n*(BUDGET+1)+len(choice-set(used))
     return choice,dict(**key,missing=exclude,chosen=encode(choice),n_new=n,total=gain,rate=r0)
    if stats.feasible:
     for gone in sorted(critical-hard):
      v,z=build(gone)
      assert z['n_new']>=1
      assert c.cap>=len(v)
      react.append(z)
    base=dict(**key,n_review=c.cap,prior=stats.feasible,prior_safe=stats.robust,open_joint=q.feasible,open_safe=q.robust)
    if not q.robust:
     planned.append(dict(**base,state='pool fails' if not q.feasible else 'pool fragile',certified=False))
     continue
    if stats.robust:
     planned.append(dict(**base,state='already robust',certified=True,new_names=0,lower=0,reviewed=encode(original),n_plans=None))
     continue
    used=set();needed=None
    now=0;low=1
    while needed is None or needed:
     gone=None if needed is None else min(needed)
     v,z=build(gone,used)
     if not now:low=max(1,z['n_new'])
     proofs.append(dict(step=now,**z))
     used |= v
     before=len(needed) if needed is not None else BUDGET+1
     needed=v.copy() if needed is None else needed&v
     assert len(needed)<before
     now+=1
    new=used-original
    assert len(new)>=low
    take=used.copy()
    for j in np.argsort(-c.score,kind='stable'):
     if len(take)>=c.cap:break
     if old[j]:take.add(cols[j])
    assert len(take-original)==len(new)
    yes=len(take)==c.cap
    planned.append(dict(**base,state='revised' if yes else 'uncertified',certified=yes,lower=low,new_names=len(new),n_plans=now,union=len(used),reviewed=encode(take) if yes else ''))
  if i%10==0:
   print(i,len(proofs),len(react),round(time.monotonic()-st,1),flush=True)
   save(pd.DataFrame(planned),'backup_partial',L)
 pd0=pd.DataFrame(planned);ps=pd.DataFrame(proofs);ar=pd.DataFrame(react)
 assert len(pd0)==182*6 and not pd0.duplicated(['rep','promise','menu']).any()
 assert not ar.duplicated(['rep','promise','menu','missing']).any()
 save(pd0,'backup_cases');save(ps,'backup_plans');save(ar,'backup_after')
 out=[]
 for (tag,k),t in pd0.groupby(['promise','menu']):
  a=t[t.state=='revised']
  b=ar[(ar.promise==tag)&(ar.menu==k)]
  out.append(dict(promise=tag,menu=k,prior=t.prior.sum(),robust=t.prior_safe.sum(),pool=t.open_safe.sum(),certified=t.certified.sum(),
       revised=len(a),low_med=a.lower.median(),new_med=a.new_names.median(),new_max=a.new_names.max(),max_union=a.union.max() if 'union' in a else None,
       exact=(a.lower==a.new_names).sum(),expost=len(b),after_med=b.n_new.median(),after_max=b.n_new.max(),after_one=(b.n_new==1).sum()))
 s=pd.DataFrame(out);save(s,'backup_summary');print(s.to_string(index=False))
if __name__=='__main__':run()
