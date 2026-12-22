"""Keep a site providing hypothetical meals out of the pool of potential station hosts.
Reconstruct the original test before changing any eligibility condition.
"""
from common import *
from withdrawals import encode,data,context,menus,groups,meet,BUDGET,TOL
from equity import maximin
from independent_bound import one
from rural_first import solution
from check_portable import decode,close

def run():
 w=read('proxy_stations',D)
 tasks=read('proxy_clues')
 s=data("stations")
 np.testing.assert_allclose(w.weight,s.pop,rtol=0,atol=1.e-7)
 ref=read('extensions',OLD/'results').query("series=='stations'").set_index('menu')
 rows=[];outcomes=[];tests=[]
 for n,k in [(0,0),(6,5),(14,7)]:
  x=data("stations")
  held=np.ones(x.n,bool)
  gone=tasks.iloc[:n].station.dropna().astype(int).tolist()
  assert len(gone)==k
  held[gone]=False
  at=np.flatnonzero(held)
  if n:
   add=w['extra'+str(n)].values
   exposed=x.foot@~held
   assert np.all(w.weight[exposed]==add[exposed])
   for p in tasks.iloc[:n].itertuples():
    if pd.notna(p.station):close(x.pop[x.foot[:,[int(p.station)]].toarray().ravel()].sum(),p.residents)
  else:add=np.zeros(len(w))
  q=add/w.weight.values
  before=np.flatnonzero(q<1);after=np.flatnonzero(q>0);h=np.r_[before,after]
  for key in ['g','home','types','foot','air']:
   setattr(x,key,getattr(x,key)[h])
  x.pop=np.r_[s.pop[before]*(1-q[before]),s.pop[after]*q[after]]
  x.existing=s.existing[h]|(np.arange(len(h))>=len(before))
  c=context(x,held);m=menus(c,c.cap);H,den=groups(c)
  base=(~s.existing)&(s.types.sum(axis=1)==0)
  W=(w.weight.values-add)*base
  mass=np.c_[W[:,None]*(s.home[:,None]==np.arange(7)),W]
  np.testing.assert_allclose(mass.sum(0)[:-1],den,rtol=0,atol=1.e-5)
  def gain(code,allowed):
   js=set(decode(code))
   assert js and js<=allowed and len(js)<=46
   return mass[s.foot[:,sorted(js)].getnnz(axis=1)>0].sum(0)
  total=rate=0.
  for name in ['inventory','circles']:
   allow=set(at[m[name]])
   ids,y,best=c.model.solve(BUDGET,m[name])
   ceiling,level,both=maximin(c.model,H,den,m[name],BUDGET,incumbent=y)
   status,tot,r,plan=meet(c,m[name],H,den,0,level)
   a=encode(at[ids])
   assert status=='joint'
   close(gain(a,allow)[-1],best);close((gain(plan,allow)[:-1]*100/den).min(),level,3.e-7)
   how,_=one(s.foot,allow,W[:,None],np.array([best+1.e-4]),46)
   why,_=one(s.foot,allow,mass,np.r_[(level+1.e-6)*den/100,0.],46)
   total=max(total,best);rate=max(rate,level)
   rows.append(dict(proxies=n,rule=name,pool=held.sum(),removed=k,reviews=c.cap,review=encode(allow),total=best,rate=level,
       total_plan=a,rate_plan=plan,maximum_check=how,rate_check=why))
  if n==0:
   close(total,ref.iloc[0].required_total);close(rate,ref.iloc[0].required_rate)
   assert c.cap==ref.iloc[0].paired_reviews
  for name in ['grouped','addresses','nominated','open']:
   allow=set(at[m[name]])
   st,t,r,sites=meet(c,m[name],H,den,total,rate)
   req=np.r_[rate*den/100,total]
   if st=='joint':
    assert (gain(sites,allow)+TOL>=req).all()
    proof='feasible plan'
   else:proof,_=one(s.foot,allow,mass,req,46)
   if not n:assert st==ref.loc[name,'state']
   outcomes.append(dict(proxies=n,rule=name,pool=held.sum(),removed=k,review=encode(allow),n=len(allow),target=total,rate=rate,possible=st=='joint',sites=sites,proof=proof))
  if n==14:
   scores=s.air.T@W
   rank=sorted(at,key=lambda j:(-scores[j],j))
   assert set(rank[:c.cap])==set(at[m['addresses']])
   def assess(choice,method,j):
    site=solution(s.foot,choice,mass,req,np.zeros((291,0),bool),46)
    ceiling=gain_max(choice)
    if site is None:proof,_=one(s.foot,choice,mass,req,46)
    else:
     proof='feasible plan'
     assert (gain(encode(site),set(choice))+TOL>=req).all()
    tests.append(dict(method=method,last=j,reviewed=len(choice),review=encode(choice),target=total,rate=rate,
        minimum_group=s.names[np.argmin(ceiling)],minimum=ceiling.min(),possible=site is not None,
        solution='' if site is None else encode(site),proof=proof))
    return site is not None
   def gain_max(js):
    return 100*mass[s.foot[:,js].getnnz(axis=1)>0,:-1].sum(axis=0)/den
   for j in range(c.cap,len(rank)+1):
    if assess(rank[:j],'extend',j):break
   else:raise AssertionError
   for j in range(c.cap+1,len(rank)+1):
    if assess(rank[:c.cap-1]+[rank[j-1]],'replace last',j):break
   else:raise AssertionError
 save(pd.DataFrame(tests),'proxy_host_repair')
 save(pd.DataFrame(rows),'proxy_host_goals')
 z=pd.DataFrame(outcomes)
 save(z,'proxy_hosts')
 print(z.drop(columns=['sites','review']).round(4).to_string(index=False))
if __name__=='__main__':run()
