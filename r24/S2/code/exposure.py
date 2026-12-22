"""Diagnose a fixed-list failure after loss, separating reach, total and incompatibility."""
from common import *
from withdrawals import data,splits,context,ids,encode,menus,groups,BUDGET,TOL
from time import monotonic
def run():
 x=data();w=read('smod_weights',D).rural.to_numpy()
 original=read('withdrawal_cases',dtype={'indispensable_ids':str})
 original=original.query("positive and feasible")
 answers=read('withdrawal_plans',dtype={'opened':str})
 bad=answers.query("method=='without_one' and status!='joint'").set_index(['rep','menu','promise','excluded'])
 before=monotonic();cases=[];exposure=[];bind=[]
 for i,h in splits():
  if not i:continue
  sample=original[original.rep==i]
  if sample.empty:continue
  c=context(x,h);menu=menus(c,c.cap)
  loc=np.flatnonzero(h);H,den=groups(c);cache={}
  active=(x.foot.getnnz(axis=1)>0)&(c.z>0)
  for r in sample.itertuples():
   key=dict(rep=i,menu=r.menu,promise=r.promise)
   rank=ids(r.indispensable_ids)
   assert len(rank)==r.indispensable and (not rank)==r.robust
   T=r.target;rate=r.rate
   G,d=(np.vstack([H,w[active]]),np.r_[den,w[c.z>0].sum()]) if r.promise=='rural' else (H,den)
   maximum=T;state=set()
   for loss in sorted(rank):
    allowed=menu[r.menu]&(loc!=loss)
    a=bad.loc[i,r.menu,r.promise,loss];assert a.status in ('out_of_reach','insufficient_total')
    ceiling=c.model.reach(np.flatnonzero(allowed))
    reach=G@ceiling.astype(float)
    failed=np.flatnonzero(reach+TOL<rate*d/100)
    assert (a.status=='out_of_reach')==bool(len(failed))
    for j in failed:
     bind.append(dict(**key,loss=loss,group='Rural' if j==7 else x.names[j],
       required=rate*d[j]/100,reach=reach[j],rate=rate,ceiling=100*reach[j]/d[j]))
    if (r.menu,loss) not in cache:
     js,y,b=c.model.solve(BUDGET,allowed)
     cache[r.menu,loss]=b,encode(loc[js])
    b,p=cache[r.menu,loss]
    total=b+TOL>=T
    floor=a.status=='insufficient_total'
    status=('incompatible' if total else 'total') if floor else ('floor' if total else 'both')
    state.add(status)
    if not floor:maximum=np.nan
    elif np.isfinite(maximum):maximum=min(maximum,a.attained_total)
    exposure.append(dict(**key,loss=loss,binding=len(failed),target=T,rate=rate,attainable_total=total,attainable_minimum=floor,
      cause=status,free=b,free_plan=p,at_floor=a.attained_total,conditional_plan=a.opened))
   relax=T-maximum
   fraction=100.*relax/T
   cases.append(dict(**key,target=T,rate=rate,robust=r.robust,essential=len(rank),causes=' '.join(sorted(state)),
      loses_floor=bool(state&{'floor','both'}),loses_total=bool(state&{'total','both'}),incompatible='incompatible' in state,
      irreparable=not np.isfinite(maximum),least_reduction=relax,reduction_pct=fraction,
      at_99=maximum+TOL>=.99*T,at_95=maximum+TOL>=.95*T))
  if i%40==0:print(i,len(exposure),round(monotonic()-before,2))
 a,b,g=map(pd.DataFrame,[exposure,cases,bind])
 assert len(a)==original.indispensable.sum() and len(b)==len(original)
 save(a,'refusal_events');save(b,'refusal_lists');save(g,'refusal_groups')
 labels=['promise','menu']
 stats=b.groupby(labels).agg(feasible=('rep','size'),robust=('robust','sum'),loses_floor=('loses_floor','sum'),
      loses_total=('loses_total','sum'),incompatible=('incompatible','sum'),at_99=('at_99','sum'),at_95=('at_95','sum'))
 stats['median_cut']=b[b.least_reduction>0].groupby(labels).least_reduction.median()
 stats['median_pct']=b[b.least_reduction>0].groupby(labels).reduction_pct.median()
 save(stats.reset_index(),'refusal_summary')
 split=a.groupby(labels+['cause']).size().unstack(fill_value=0)
 save(split.reset_index(),'refusal_breakdown')
 print(stats.round(3).to_string());print(split.to_string())
if __name__=='__main__':run()

