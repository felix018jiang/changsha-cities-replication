"""Withdrawal of all central supply offers in one locality before site selection."""
from common import *
from withdrawals import data,context,splits,menus,groups,ids,encode,BUDGET
from time import monotonic
def run():
 start=monotonic()
 tags=read('supply_tags',D)
 assert tags.site.tolist()==list(range(566))
 units={};loc=tags.loc[tags.Zuojiatang,'locality'].unique().item()
 for key,cond in [('central',tags.central),('commissioned',tags.central&tags.commissioned)]:
  units[key]={g:set(t.site) for g,t in tags.loc[cond].groupby('locality') if len(t)>=2}
 print('Supply groups with multiple offers',[(k,len(v)) for k,v in units.items()])
 past=read('matched_stability',dtype={'list_code':str}).query('positive').set_index(['rep','promise','menu'])
 pairs=read('paired_losses').query("one").set_index(['rep','promise','menu'])
 plans={k:[ids(v) for v in q.sites] for k,q in read('matched_replies',dtype={'sites':str}).query('status=="joint"').groupby(['rep','promise','menu'])}
 rev=read('nominated_minimum_cost',dtype={'reviewed':str}).set_index(['rep','promise'])
 alt={k:[ids(y) for y in f.chosen] for k,f in read('nominated_minimum_proof',dtype={'chosen':str}).groupby(['rep','promise'])}
 x=data();rural=read('smod_weights',D).rural.values
 rows=[];scenarios=[]
 for i,given in splits():
  if i not in pairs.index.get_level_values('rep'):continue
  c=context(x,given);cols=np.flatnonzero(given)
  use=(x.foot.getnnz(axis=1)>0)&(c.z>0)
  H,den=groups(c)
  for tag in ('two','rural'):
   h=H if tag=='two' else np.vstack([H,rural[use]])
   d=den if tag=='two' else np.r_[den,rural[c.z>0].sum()]
   a=past.loc[(i,tag,'open')]
   w=np.vstack([h,c.w]); req=np.r_[a.rate*d/100,a.total]
   for name in ('open','nominated','revised','addresses','grouped'):
    if (i,tag,name) not in pairs.index:continue
    row=pairs.loc[(i,tag,name)]
    key=(i,tag,'nominated' if name=='revised' else name)
    base=past.loc[key]
    if base.robust:allowed=ids(base.list_code);solutions=plans[key].copy()
    else:
     assert name=='revised'
     allowed=ids(rev.loc[i,tag].reviewed);solutions=alt[i,tag].copy()
    assert allowed<=set(cols) and solutions
    attempts={}
    for group,sets in units.items():
     common=dict(rep=i,promise=tag,menu=name,group=group)
     fails=[];sizes=[];focus=0
     for local,supply in sets.items():
      loss=frozenset(allowed&supply)
      if len(loss)<2:continue
      sizes.append(len(loss))
      if local==loc:focus=len(loss)
      if loss not in attempts:
       selected=next((s for s in solutions if not s&loss),None)
       method='existing'
       if selected is None:
        ok=np.isin(cols,list(allowed-loss))
        if np.any(w[:,c.model.reach(np.flatnonzero(ok))].sum(axis=1)+3.e-5<req):
         method='limit'
        else:
         try:
          js,_,_=c.model.solve(BUDGET,ok,floor=list(zip(w,req)),minimum=True)
          method='new';selected=set(cols[js]);solutions.append(selected)
         except RuntimeError as e:
          if 'infeasible' not in str(e).lower():raise
          method='infeasible'
       if selected is not None:
        assert selected and selected<=allowed-loss and len(selected)<=BUDGET
        reached=c.model.reach(np.flatnonzero(np.isin(cols,list(selected))))
        assert np.all(w[:,reached].sum(axis=1)+3.e-5>=req)
       attempts[loss]=(method,selected)
      method,selected=attempts[loss]
      if selected is None:fails.append(local)
      rows.append(dict(**common,locality=local,focus=local==loc,offers=len(loss),removed=encode(loss),
        success=selected is not None,method=method,sites=encode(selected or [])))
     scenarios.append(dict(**common,pairs=bool(row.both),multiple=len(sizes),largest=max(sizes,default=0),
       focus=focus,focus_lost=loc in fails,groups_failed=len(fails),protected=not fails))
  if i%25==0:print('Partition',i,'trials',len(rows),round(monotonic()-start,2),flush=True)
 z=pd.DataFrame(scenarios)
 save(z,'supply_cases');save(pd.DataFrame(rows),'supply_trials')
 t=z.assign(both=z.pairs&z.protected,exposed=z.multiple>0,local=z.focus>0).groupby(['promise','menu','group']).agg(one=('rep','size'),exposed=('exposed','sum'),protected=('protected','sum'),pairs=('pairs','sum'),both=('both','sum'),local=('local','sum'),focus_lost=('focus_lost','sum')).reset_index()
 save(t,'supply_summary')
 print(t.to_string(index=False))
if __name__=='__main__':run()
