"""Independent enumeration of all choices, neighbourhood obligations and review supersets."""
from common import *
from itertools import combinations
from collections import defaultdict
from math import comb
def check():
 report=[]
 z=read('pilot_priority')
 e=read('pilot_examples')
 t=read('pilot_depth')
 g=read('pilot_groups')
 f=read('wuhan_attendance').set_index('id')
 refs=read('WEDZ_pilots',D,keep_default_na=False)
 assert refs.community.tolist()==['Ningkangyuan','Jinse Gangwan','Putan']
 assert refs.matched.tolist()==['WH11 WH13','','WH07']
 pilots={'Zhuankou','Zhuanyang','Junshan'}
 assert pilots==set(refs.street)
 for a in refs.itertuples():
  names=a.matched.split()
  assert f.loc[names].street.eq(a.street).all()
  assert a.matched_total==sum(f.loc[names].approved_visits) and a.matched_count==len(names)
  subset=f[f.street==a.street]
  assert len(subset)==a.notice_rows and int(subset.approved_visits.sum())==a.subdistrict_total
 for unit in ['Community','Outlet']:
  totals={q:int(v) for q,v in f.approved_visits.items()}
  compulsory={'WH11','WH13','WH07'}
  if unit=='Community':
   totals['WH13']+=totals.pop('WH11')
   compulsory.remove('WH11')
  places=set(totals);street=f.street.to_dict()
  hosts={p for p in places if street[p] in pilots}
  n=len(places);k=9 if unit=='Outlet' else 8
  trial={frozenset(v):(sum(totals[p] for p in v),len({street[p] for p in v if totals[p]})) for v in combinations(sorted(places),k)}
  assert len(trial)==comb(n,k)
  best=max(q for q,d in trial.values())
  for pct in [80,90,95,100]:
   required=(best*pct+99)//100
   def view(a):
    result=a[(a.unit==unit)&(a.threshold==pct)]
    assert result.n.eq(n).all() and result.k.eq(k).all() and result.best.eq(best).all()
    assert result.minimum.eq(required).all() and result.core.eq(len(compulsory)).all() and result.streets.eq(len(hosts)).all()
    return result
   curves=view(z)
   examples=view(e)
   examples_found=0
   eligible={j for j,(amount,count) in trial.items() if amount>=required and count==5}
   assert curves.joint_all.eq(len(eligible)).all()
   for rule in [True,False]:
    cases=curves[curves.hold_names==rule]
    assert sorted(cases.priority)==list(range(len(compulsory) if rule else 0,k+1))
    for r in cases.itertuples():
     cand={j for j in trial if (not rule or compulsory<=j) and len(j&hosts)>=r.priority}
     v=examples[(examples.hold_names==rule)&(examples.priority==r.priority)]
     assert len(cand)==r.possible and max(trial[j][0] for j in cand)==r.maximum
     assert r.breadth==max(trial[j][1] for j in cand)
     assert r.volume_only==sum(trial[j][0]>=required for j in cand)
     represents={j for j in cand if trial[j][1]==5}
     assert r.area_only==len(represents) and r.joint==len(eligible&cand)
     high=max([trial[j][0] for j in represents],default=0)
     assert (pd.isna(r.volume_at_five) and high==0) or high==r.volume_at_five
     assert len(v)==int(r.joint>0) and r.free==k-r.priority
     if len(v):
      obj=v.iloc[0];s=frozenset(obj.selected.split())
      assert s in eligible&cand and len(s&hosts)==obj.inside and trial[s][0]==obj.visits==high
      examples_found+=1
   assert examples_found==len(examples)
   # Count supersets by direct addition of every possible complement to a successful list.
   d=view(t)
   for name,initial in [('Names',compulsory),('Hosts',hosts)]:
    hits=defaultdict(int);rows=d[d.priority==name]
    assert sorted(rows.review)==list(range(max(k,len(initial)),n+1))
    for win in eligible:
     used=set(win)|initial
     spare=sorted(places-used)
     for j in range(len(spare)+1):
      for extras in combinations(spare,j):hits[frozenset(used.union(extras))]+=1
    for q in rows.itertuples():
     vals=[v for s,v in hits.items() if len(s)==q.review]
     size=comb(len(places)-len(initial),q.review-len(initial))
     assert size==q.pools and len(vals)==q.pass_count
     assert max(vals,default=0)==q.max_choices and (0 if len(vals)<size else min(vals))==q.min_choices
    assert rows.earliest.eq(rows[rows.pass_count>0].review.min()).all()
    assert rows.latest.eq(rows[rows.pass_count==rows.pools].review.min()).all()
   a=view(g);assert a.places.nunique()==len(a)==10 and a.observed.sum()==1
   for q in a.itertuples():
    group=set(q.places.split('|'))
    assert len(group)==3 and group<=set(street.values()) and q.observed==(group==pilots)
    inside={j for j in places if street[j] in group}
    assert q.group_n==len(inside) and q.cap==min(k,len(inside))
    high=[j for j in trial if len(j&inside)==q.cap]
    assert max(trial[j][0] for j in high)==q.best_at_cap and max(trial[j][1] for j in high)==q.max_areas
    assert q.joint_at_cap==len(set(high)&eligible)
    assert q.volume==max(len(j&inside) for j,(val,m) in trial.items() if val>=required)
    assert q.area==max(len(j&inside) for j,(val,m) in trial.items() if m==5)
    assert q.both==max(len(j&inside) for j in eligible) and q.released==q.cap-q.both
   report.append(dict(unit=unit,threshold=pct,subsets=len(trial),joint=len(eligible),priority=len(curves),
        reviews=len(d),witnesses=examples_found,triples=len(a)))
 out=pd.DataFrame(report)
 assert len(z)==out.priority.sum() and len(d)>0 and len(g)==out.triples.sum()
 assert len(t)==out.reviews.sum() and len(e)==out.witnesses.sum()
 save(out,'pilot_checked')
 print('Pilot priorities, choices and release conditions checked',out.sum(numeric_only=True).to_dict())
if __name__=='__main__':check()
