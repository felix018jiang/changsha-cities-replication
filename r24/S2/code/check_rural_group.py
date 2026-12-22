"""Check rural recall by reranking all ties. Use separate integer programs for national overlap."""
from common import *
from collections import Counter
from itertools import permutations,product
from scipy.optimize import Bounds,LinearConstraint,milp
from math import factorial,prod
def replay():
 tab=read('rural_units',D)
 ties=read('township_ties');brief=read('township_summary')
 choices=read('rural_ties')
 assert len(ties)==192 and len(brief)==16
 for (key,quarter,outcome,rule),branch in ties.groupby(['key','earlier','later','rule']):
  values=tab[tab.quarter==quarter].set_index(key)
  y=tab[tab.quarter==outcome].set_index(key)
  points=values.units.to_dict();loc=values.township.to_dict()
  size=values.units.value_counts().to_dict()
  potential={s:y.at[s,'township'] for s in y.index if s in values.index}
  assert len(branch)==prod(factorial(c) for c in size.values())
  for s,u in potential.items():assert loc[s]==u
  limit=values.units.groupby(values.township).sum().to_dict()
  patterns=[permutations(sorted(j for j in points if points[j]==v)) for v in sorted(size,reverse=True) if size[v]>1]
  expected=Counter()
  for tieset in product(*patterns):
   rank={k:n for row in tieset for n,k in enumerate(row)}
   score=lambda j:(-points[j],rank.get(j,0))
   rep={t:min((k for k in points if loc[k]==t),key=score) for t in set(loc.values())}
   def priority(j):
    t=loc[j]
    if rule=='D':return score(j)
    if rule=='G':return score(rep[t]),score(j)
    if rule=='S':return -limit[t],score(rep[t]),score(j)
    assert rule=='N'
    return int(rep[t]!=j),score(j)
   order=sorted(points,key=priority)
   first=next(k for k in range(1,len(order)+1) if {potential[j] for j in order[:k] if j in potential}==set(potential.values()))
   expected[' '.join(sorted(order[:16])),first]+=1
  assert Counter(zip(branch.selected,branch['first']))==expected
  row=brief.query('key==@key and earlier==@quarter and rule==@rule').iloc[0]
  assert row.ties==len(branch) and row.lists==branch.selected.nunique()
  if rule in ['D','N']:
   b='Area' if rule=='N' else 'Volume'
   old=choices.query('key==@key and earlier==@quarter and rule==@b')
   assert Counter(old.selected)==Counter(branch.selected)
  for r in branch.itertuples():
   chosen=set(r.selected.split())
   assert len(chosen)==r.k==16 and r.available==len(set(potential.values())) and r.recurring==len(potential)
   stay=y.loc[y.index.isin(chosen)]
   assert r.towns==stay.township.nunique() and r.retained==len(stay)
   assert min(stay.loc[stay.index!=s].township.nunique() for s in chosen)==r.worst
   if outcome=='2026Q2':assert r.units==stay.units.sum()
   else:assert pd.isna(r.units)
  for field in ['towns','first','retained','worst','units']:
   for op in ['min','max']:
    y0=getattr(branch[field],op)();y1=row[op+'_'+field]
    assert y0==y1 or (pd.isna(y0) and pd.isna(y1))
 m=read('Nanchang_links',D).query("group=='Rural releases'").set_index('record')
 links={'linked':['township and label'],'village':['township and label','village only'],'all partial':['township and label','village only','other sublocation']}
 h=read('township_visibility');z=read('township_frontier')
 assert len(h)==15 and len(z)==9
 for r in h.itertuples():
  allrows=tab.drop_duplicates('strict_key') if r.quarter=='All labels' else tab[tab.quarter==r.quarter]
  rows=allrows[allrows.strict_key.map(m.status).isin(links[r.scope])]
  assert len(rows)==r.linked and r.seen==rows.township.nunique()
  assert r.n==len(allrows) and r.townships==allrows.township.nunique()
  if r.quarter in ['2026Q3','All labels']:assert pd.isna(r.all_units) and pd.isna(r.seen_units)
  else:assert r.seen_units==rows.units.sum() and r.all_units==allrows.units.sum()
 for r in z.itertuples():
  items=tab[tab.quarter==r.earlier].set_index('strict_key')
  later=tab[tab.quarter==r.later].set_index('strict_key').reindex(items.index)
  seen=m.loc[items.index,'status'].isin(links[r.scope]).values
  group=pd.get_dummies(later.township,dtype=float).values.T
  value=later.units.fillna(0).to_numpy() if r.measure=='Units' else later.township.notna().astype(float).values
  assert group[:,seen].any(1).sum()==r.linked_towns and group.shape[0]==r.towns and seen.sum()==r.available
  p=len(items);assert r.k==16 and p==29
  def solve(cost,minimum=None):
   constraints=[LinearConstraint(np.ones(p),r.k,r.k),LinearConstraint(group,1,np.inf)]
   if minimum:constraints.append(LinearConstraint(value,minimum,np.inf))
   ans=milp(np.array(cost,float),integrality=np.ones(p),bounds=Bounds(0,1),constraints=constraints,options={'mip_rel_gap':0})
   assert ans.success and abs(ans.fun-round(ans.fun))<1.e-7
   return round(ans.fun)
  assert -solve(-value)==r.qualified and solve(~seen)==r.needed
  assert r.maximum==int(np.sort(value)[-r.k:].sum()) and r.target==int(np.ceil(.9*r.maximum))
  assert solve(~seen,r.target)==r.needed_joint
  idx=items.index.isin(r.selected.split())
  assert sum(idx)==r.k and (~seen&idx).sum()==r.needed_joint and (group[:,idx].sum(1)>=1).all()
  assert value[idx].sum()==r.score>=r.target
 print('Verified',len(ties),'rankings,',len(z)*3,'independent optimisations and',len(h),'visibility summaries')
if __name__=='__main__':replay()
