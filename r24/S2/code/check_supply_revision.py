"""Verify a common pre-response revision under individual and area supply withdrawals."""
from common import *
from check_settlement import check,ids
from check_minimum import certify
def run():
 tags=read('supply_tags',D)
 units=[set(v.site) for _,v in tags.query('central').groupby('locality')]
 claims=read('supply_revision_changes',dtype={'list_code':str,'scenarios':str})
 plans=read('supply_revision_proof',dtype={'sites':str})
 grouped={k:f.sites.tolist() for k,f in plans.groupby(['rep','promise'])}
 earlier=read('supply_cases').query('group=="central"').set_index(['rep','promise','menu'])
 possible={(i,t) for (i,t,m),r in earlier.iterrows() if m=='open' and r.protected}
 assert possible==set(zip(claims.rep,claims.promise))==set(grouped) and len(claims)==len(possible)
 nom=read('paired_losses').query('menu=="nominated"').set_index(['rep','promise'])
 known=read('nominated_minimum_checked').set_index(['rep','promise'])
 out=[]
 def audit(rep,pool,lists,foot,ind,home,p,den,rural,quota,T,floor,actual):
  for r in claims.query('rep==@rep').itertuples():
   key=rep,r.promise
   old=lists['nominated'];current=set(ids(r.list_code))
   assert len(current)==len(old)==quota==r.names and current<=set(pool)
   prior=0 if nom.loc[key].one else int(known.loc[key].changes)
   assert r.one_cost==prior and len(current-old)==r.cost and r.additional==r.cost-prior>=0
   assert r.warm==earlier.loc[(rep,r.promise,'revised')].protected
   assert (r.cost==0)==(nom.loc[key].one and earlier.loc[(rep,r.promise,'nominated')].protected)
   weights=rural if r.promise=='rural' else None
   choices=grouped.pop(key)
   assert len(choices)==r.plans
   sets=[]
   for portfolio in choices:
    hit,value,rate=actual(portfolio,current)
    if weights is not None:rate=min(rate,100*weights[hit].sum()/weights[ind].sum())
    assert value+3.e-5>=T and rate+2.e-7>=floor
    sets.append(set(ids(portfolio)))
   used=set.union(*sets)
   assert len(used)==r.used and used-old==current-old and not set.intersection(*sets)
   group_count=0
   for unit in units:
    if len(unit&current)<2:continue
    group_count+=1
    assert any(not plan&unit for plan in sets)
   cuts=[] if pd.isna(r.scenarios) else [tuple(ids(x)) for x in r.scenarios.split('|')]
   assert len(set(cuts))==len(cuts)
   # A smaller failing group is a valid relaxation of withdrawal of the full group.
   assert all(c and set(c)<=set(pool) and (len(c)==1 or any(set(c)<=g for g in units)) for c in cuts)
   method='one withdrawal';bound=prior
   if r.additional>0:
    assert cuts
    method,_,bound=certify(pool,old,foot,ind,home,p,den,weights,T,floor,cuts,r.cost)
    assert bound>r.cost-1+1.e-5 and bound<=r.cost+2.e-5
   out.append(dict(rep=rep,promise=r.promise,one=prior,cost=r.cost,
    extra=r.additional,warm=r.warm,individual=quota,groups=group_count,proof=method,bound=bound))
 check(audit)
 assert not grouped and len(out)==len(claims)
 t=pd.DataFrame(out)
 print(t.groupby(['promise','warm','proof']).cost.agg(['size','min','median','max']))
 print(t[['individual','groups']].sum())
 save(t,'supply_revision_verified')
if __name__=='__main__':run()
