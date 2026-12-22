"""Independent lower bound for additions, and explicit replay of every possible missing pair."""
from common import *
from check_settlement import check,ids
from check_minimum import certify
from itertools import combinations
def run():
 claims=read('pair_revision_changes',dtype={'scenarios':str,'list_code':str})
 proofs=read('pair_revision_proof',dtype={'sites':str})
 grouped={k:f.sites.tolist() for k,f in proofs.groupby(['rep','promise'])}
 cases=read('paired_losses')
 tested=set((v.rep,v.promise) for v in cases.itertuples() if v.menu=='open' and v.both)
 assert set(zip(claims.rep,claims.promise))==tested==set(grouped) and len(claims)==len(tested)
 nom=cases.query('menu=="nominated"').set_index(['rep','promise'])
 checked=read('nominated_minimum_checked').set_index(['rep','promise'])
 out=[]
 def audit(rep,pool,lists,foot,ind,home,p,den,rural,quota,T,floor,actual):
  for row in claims[claims.rep==rep].itertuples():
   tag=(rep,row.promise)
   prior=nom.loc[tag]
   if prior.one:before=0
   else:
    a=checked.loc[tag];assert a.exact
    before=int(a.changes)
   assert before==row.one_cost and row.original_safe==prior.both
   simple=0 if prior.both else 1+before
   assert row.simple==simple and row.lower>=simple and row.exact==(row.two_cost==row.lower)
   old=lists['nominated'];current=set(ids(row.list_code))
   assert len(old)==len(current)==quota==row.names and current<=set(pool)
   assert len(current-old)==row.two_cost and (row.two_cost==0)==prior.both
   rural_mass=rural if row.promise=='rural' else None
   # Independently read all response plans, then check all unordered pairs by enumeration.
   responses=grouped.pop(tag)
   assert len(responses)==row.plans
   capacity={j:0 for j in current}
   for r,portfolio in enumerate(responses):
    covered,gain,minimum=actual(portfolio,current)
    if rural_mass is not None:
     minimum=min(minimum,100*rural_mass[covered].sum()/rural_mass[ind].sum())
    assert gain+3.e-5>=T and minimum+2.e-7>=floor
    for j in ids(portfolio):capacity[j]|=1<<r
   used={j for j,v in capacity.items() if v>0}
   assert len(used)==row.used and used-old==current-old
   mask=(1<<row.plans)-1
   assert all((capacity[j]|capacity[k])!=mask for j,k in combinations(current,2))
   pairs=quota*(quota-1)//2
   method='original' if prior.both else 'deletion bound'
   b=simple
   scenarios=[] if pd.isna(row.scenarios) else [tuple(ids(x)) for x in row.scenarios.split('|')]
   assert len(set(scenarios))==len(scenarios) and all(len(z) in (1,2) and set(z)<=set(pool) for z in scenarios)
   if row.lower>simple:
    assert scenarios
    method,_,b=certify(pool,old,foot,ind,home,p,den,rural_mass,T,floor,scenarios,row.lower)
    assert b>row.lower-1+1.e-5 and b<=row.two_cost+2.e-5
   out.append(dict(rep=rep,promise=row.promise,pairs=pairs,plans=len(responses),cost_one=before,
     cost_two=row.two_cost,simple=simple,lower=row.lower,exact=row.exact,proof=method,bound=b))
 check(audit)
 assert not grouped and len(out)==len(claims)
 table=pd.DataFrame(out)
 print(table.groupby(['promise','proof']).cost_two.agg(['size','median','max']).to_string())
 print(table.pairs.sum(),'all pairs tested')
 save(table,'pair_revision_verified')
if __name__=='__main__':run()
