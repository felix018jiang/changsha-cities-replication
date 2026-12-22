"""Compare identical place-based screens on the dated rural releases, using aggregate rows only."""
from common import *
from itertools import permutations,product
from collections import Counter,defaultdict
def solve(labels,towns,active,values,seen,k):
 # Best subsequent score at each exact list length, set of represented townships and hidden count.
 target=sorted(set(towns[j] for j in active))
 bits={t:1<<i for i,t in enumerate(target)}
 dp={(0,0,0):(0,())}
 for j in labels:
  bit=bits[towns[j]] if j in active else 0
  miss=int(j not in seen)
  for (n,mask,h),(score,kept) in sorted(dp.items(),reverse=True):
   if n==k:continue
   key=n+1,mask|bit,h+miss
   updated=score+values.get(j,0)
   if key not in dp or dp[key][0]<updated:dp[key]=(updated,kept+(j,))
 allmask=(1<<len(target))-1
 best=max(s[0] for (n,m,h),s in dp.items() if n==k)
 assert best==sum(sorted(values.values(),reverse=True)[:k])
 feasible={h:s for (n,m,h),s in dp.items() if n==k and m==allmask}
 threshold=(9*best+9)//10
 cost=min(feasible)
 ok=[h for h in feasible if feasible[h][0]>=threshold]
 picked=min(ok) if ok else None
 value,chosen=feasible[cost if picked is None else picked]
 return dict(towns=len(target),qualified=max(feasible[h][0] for h in feasible),maximum=best,target=threshold,
  needed=cost,needed_joint=picked,score=value,selected=' '.join(chosen))
def main():
 a=read('rural_units',D)
 m=read('Nanchang_links',D).query("group=='Rural releases'").set_index('record')
 assert set(a.strict_key)==set(m.index)
 rules={'linked':m.linked.eq(True),'village':m.linked.eq(True)|m.status.eq('village only'),'all partial':m.status.ne('no link')}
 missing=[];groups=[];front=[]
 for tag,keep in rules.items():
  selected=set(m.index[keep])
  for period,f in list(a.groupby('quarter'))+[('All labels',a.drop_duplicates('strict_key'))]:
   h=f[f.strict_key.isin(selected)]
   def units(x):return x.units.sum() if period not in ('2026Q3','All labels') else None
   missing.append(dict(scope=tag,quarter=period,n=len(f),linked=len(h),townships=f.township.nunique(),
     seen=h.township.nunique(),all_units=units(f),seen_units=units(h)))
 for key in ['strict_key','alternative_key']:
  for earlier,later in [('2025Q4','2026Q2'),('2026Q1','2026Q3')]:
   x=a[a.quarter==earlier].sort_values('source_order').set_index(key,drop=False)
   y=a[a.quarter==later].set_index(key)
   town=x.township.to_dict();prior=x.units.astype(int).to_dict()
   k=int(155/284*len(x)+.5)
   assert x.index.is_unique and y.index.is_unique and k==16 and len(x)==29
   active=set(x.index)&set(y.index);universe={town[j] for j in active}
   scores={j:int(y.at[j,'units']) for j in active} if later=='2026Q2' else None
   w=defaultdict(list)
   for j,val in prior.items():w[val].append(j)
   tied=[list(permutations(w[v])) for v in sorted(w,reverse=True)]
   ref=dict(key=key,earlier=earlier,later=later,k=k)
   for index,order in enumerate(product(*tied)):
    desc=[j for part in order for j in part]
    blocks=defaultdict(list)
    for j in desc:blocks[town[j]].append(j)
    reps=[b[0] for b in blocks.values()]
    total=sorted(blocks.values(),key=lambda b:-sum(prior[j] for j in b))
    rankings={'G':[j for block in blocks.values() for j in block],'D':desc,'N':reps+[j for j in desc if j not in reps],
              'S':[j for block in total for j in block]}
    for rule,seq in rankings.items():
     assert len(set(seq))==len(x)==len(seq)
     keep=seq[:k];follow=[j for j in keep if j in active]
     actual=Counter(town[j] for j in follow)
     reach=max(min(seq.index(j)+1 for j in active if town[j]==u) for u in universe)
     groups.append(dict(**ref,tie=index,rule=rule,prior=len(blocks),now=y.township.nunique(),available=len(universe),
       recurring=len(active),retained=len(follow),towns=len(actual),worst=len(actual)-int(1 in actual.values()),
       first=reach,units=sum(scores[j] for j in follow) if scores else None,selected=' '.join(sorted(keep))))
   # Restrict matching to strict labels in this diagnostic. The December directory was not known in spring.
   if key=='strict_key':
    for tag,keep in rules.items():
     seen=set(m.index[keep])
     objectives={'Labels':dict.fromkeys(active,1)}
     if scores:objectives['Units']=scores
     for test,weight in objectives.items():
      front.append(dict(**ref,scope=tag,measure=test,available=len(set(x.index)&seen),
        linked_towns=len({town[j] for j in active&seen}),**solve(list(x.index),town,active,weight,seen,k)))
 summary=[];t=pd.DataFrame(groups)
 for cols,q in t.groupby(['key','earlier','later','rule']):
  r=dict(zip(['key','earlier','later','rule'],cols));r.update(ties=len(q),lists=q.selected.nunique(),available=q.available.max(),later_towns=q['now'].max())
  for name in ['retained','towns','worst','first','units']:
   r['min_'+name]=q[name].min();r['max_'+name]=q[name].max()
  summary.append(r)
 for tag,table in [('ties',t),('summary',pd.DataFrame(summary)),('visibility',pd.DataFrame(missing)),('frontier',pd.DataFrame(front))]:
  save(table,'township_'+tag)
  print(tag,len(table))
if __name__=='__main__':main()
