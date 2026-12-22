"""Recompute exposure by public account and conditional supply commitment."""
from common import *
def parse(v):
 return set(int(t) for t in v.split()) if isinstance(v,str) else set()
def run():
 a=read('firm_edits',dtype={'secure':str})
 b=read('withdrawal_cases',dtype={'indispensable_ids':str}).query('positive')
 ev=read('refusal_events').query("menu=='open'")
 group=read('refusal_groups').query("menu=='open'")
 history=read('premise_trace').set_index('site')
 answers=[];firms=[]
 for promise in ['two','rural']:
  q=b.query("promise==@promise and menu=='open' and feasible and not robust").set_index('rep')
  h=a.query("promise==@promise").set_index('rep').sort_index()
  assert h.index.equals(q.sort_index().index) and h.index.is_unique
  s=q.indispensable_ids.map(parse)
  assert h.secure.map(parse).equals(s.sort_index())
  initial=h.feasible;zero=h.minimum.eq(0)
  assert (initial|~zero).all()
  for level,v in [('one',h.unavoidable==1),('two to three',h.unavoidable.between(2,3)),('four plus',h.unavoidable>=4),('all',h.unavoidable>=1)]:
   t=h.loc[v]
   firms.append(dict(promise=promise,level=level,n=len(t),median_required=t.unavoidable.median(),max_required=t.unavoidable.max(),
      unique=len(set.union(*s.loc[t.index].tolist())) if len(t) else 0,
      nominations=t.feasible.sum(),without_edits=t.minimum.eq(0).sum(),only_if_revised=t.minimum.gt(0).sum(),
      other_losses=(t.feasible&t.minimum.gt(0)).sum(),missing=t.missing.gt(0).sum(),median_changes=t.minimum.median(),
      median_positive=t.loc[t.minimum.gt(0),'minimum'].median(),max_changes=t.minimum.max()))
  for j,place in [(67,'Mawangdui'),(542,'Jiangbin')]:
   e=ev[(ev.promise==promise)&(ev.loss==j)]
   g=group[(group.promise==promise)&(group.loss==j)]
   assert set(e.rep)==set(s[s.map(lambda z:j in z)].index)
   assert len(e)==history.at[j,promise]
   single=s.map(lambda z:z=={j})
   diff=e.target-e.at_floor
   assert len(g)==e.cause.isin(['floor','both']).sum()
   answers.append(dict(promise=promise,place=place,site=j,grade=history.at[j,'grade'],exposed=len(e),
       sole=single.sum(),others=len(e)-single.sum(),only_total=e.cause.eq('total').sum(),
       only_floor=e.cause.eq('floor').sum(),floor_group=' '.join(sorted(set(g.group))),
       neither=e.cause.eq('both').sum(),incompatible=e.cause.eq('incompatible').sum(),
       median_gap=diff.dropna().median() if diff.notna().any() else None,
       largest_gap=diff.max() if diff.notna().any() else None))
 t=pd.DataFrame(firms);u=pd.DataFrame(answers)
 save(t,'firm_levels');save(u,'participation_links')
 print(t.to_string(index=False));print(u.to_string(index=False))
if __name__=='__main__':run()
