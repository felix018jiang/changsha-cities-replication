"""Audit each free maximum and each best total under the original territorial constraints."""
from common import *
from check_settlement import check
from check_portable import close,decode
from independent_bound import one
from time import monotonic
def audit():
 events=read('refusal_events',dtype={'free_plan':str,'conditional_plan':str})
 facts=read('refusal_lists')
 raw=read('withdrawal_cases',dtype={'indispensable_ids':str}).query('positive and feasible').set_index(['rep','menu','promise'])
 tested=[]
 grouped={k:list(v.itertuples()) for k,v in events.groupby(['rep','menu','promise'])}
 t=monotonic()
 def visit(rep,pool,lists,foot,ind,home,p,den,rural,quota,T,floor,actual):
  w=p*ind
  by=w[:,None]*(home[:,None]==np.arange(7))
  cache={}
  for a in facts[facts.rep==rep].itertuples():
   key=rep,a.menu,a.promise
   close(a.target,T);close(a.rate,floor)
   source=raw.loc[key]
   G=np.column_stack([by,rural*ind]) if a.promise=='rural' else by
   need=G.sum(0)*floor/100.
   worst=T
   rec=grouped.get(key,[])
   assert len(rec)==a.essential and {r.loss for r in rec}==set(decode(source.indispensable_ids))
   for r in rec:
    group=lists[r.menu]-{r.loss};free=decode(r.free_plan)
    assert set(free)<=group and len(free)<=46
    def obtain(t):return foot[:,sorted(t)].getnnz(axis=1)>0
    close(w[obtain(free)].sum(),r.free)
    trial=(r.menu,r.loss)
    if trial not in cache:cache[trial]=one(foot,group,w[:,None],np.r_[r.free+1.e-4],46)
    reason,c=cache[trial];test=None;y=None
    assert (r.free+2.e-5>=T)==r.attainable_total
    outside=G[obtain(group)].sum(0)+2.e-5<need
    assert r.binding==outside.sum() and r.attainable_minimum==bool(not outside.any())
    cause={ (True,True):'incompatible',(False,True):'total',(True,False):'floor',(False,False):'both'}
    assert cause[r.attainable_total,r.attainable_minimum]==r.cause
    if r.attainable_minimum:
     home_served,got,_=actual(r.conditional_plan,group)
     assert np.all(G[home_served].sum(0)>=need-2.e-5)
     close(got,r.at_floor)
     test,y=one(foot,group,np.column_stack([G,w]),np.r_[need,r.at_floor+1.e-4],46)
     if worst is not None:worst=min(worst,got)
    else:worst=None
    tested.append(dict(rep=rep,menu=r.menu,promise=r.promise,loss=r.loss,free_test=reason,free_bound=c,
         at_minimum_test=test,at_minimum_bound=y))
   assert a.irreparable==(worst is None) and a.robust==source.robust
   if worst is None:
    assert pd.isna(a.least_reduction) and not a.at_99 and not a.at_95
   else:
    close(a.least_reduction,T-worst)
    assert a.at_99==(worst+2.e-5>=T*.99)
    assert a.at_95==(worst+2.e-5>=T*.95)
  if rep%40==0:print(rep,len(tested),round(monotonic()-t,2))
 check(visit)
 assert len(tested)==len(events) and len(facts)==len(raw)
 save(pd.DataFrame(tested),'refusal_event_checks')
 dump(dict(events=len(events),lists=len(facts),floor_maxima=int(events.attainable_minimum.sum())),V/'exposures.json')
if __name__=='__main__':audit()

