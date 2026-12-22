"""Replay selection of the possible locations corresponding to five Hunan awards.
All partitions use the archived S2 shortlist and walking network. Re-derive the
principal two ranking rules and the geographic groups independently of those lists.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.sparse import load_npz
root=Path(__file__).resolve().parents[1]
variants=('rural','ruralroadscore','ruralair','rurallinks100','rural540','rural960','rural1500','ruralfree')
def build(s2,out):
 data=pd.read_csv(root/'data'/'hunan_links.csv')
 n_awards=pd.read_csv(root/'data'/'hunan_jurisdictions.csv').municipality.count()
 assert n_awards==5 and len(data)==7 and data.entry.nunique()==5
 assert data.role.value_counts().to_dict()=={'Main':2,'Community':3,'Alternative':1,'Excluded':1}
 assert data.query("role=='Main'").entry.tolist()==[1,13]
 summary=[];check=[];cases=[]
 for city,locations in data.groupby('city',sort=False):
  standard={}
  for variant in variants:
   key=city+'_'+variant
   tab=pd.read_csv(s2/'results'/(key+'_siting.csv'))
   assert tab.shape[0]==800 and tab.city.eq(city).all() and tab.scenario.eq(variant).all() and tab.mult.eq(.5).all()
   assert not tab.duplicated(['rep','menu']).any() and set(tab.rep)==set(range(1,201))
   lookup=tab.set_index(['rep','menu']).list_code.map(lambda s:frozenset(map(int,s.split()))).to_dict()
   Q=int(tab.query('menu=="D"').n_reviewed.unique().item());B=int(tab.openings.unique().item())
   core=variant in ('rural','ruralroadscore')
   if core:
    src=s2/'data'/'profiles'
    with np.load(src/(key+'.npz'),allow_pickle=False) as z:
     mass=z['mass'];district=z['district'];blocks=z['groups_G'];cuts=z['offset_G']
    A=load_npz(src/(key+'_cover.npz')).astype(np.int32).tocsr()
    J=load_npz(src/(key+'_air.npz')).astype(np.int32).tocsr()
    if variant=='ruralroadscore':assert (A!=J).nnz==0
    n=A.shape[1]
    assert sorted(blocks)==list(range(n)) and mass.shape[0]==A.shape[0]
    urban=mass[:,-3:]
    singles=urban*(np.diff(A.indptr)==1)[:,None]
    potential=A.T@urban
    exclusive=A.T@singles
    group=np.empty(n,int);group[blocks]=np.repeat(np.arange(len(cuts)-1),np.diff(cuts))
    sizes=np.diff(cuts)[group]
    nd=mass.shape[1]-3;quota=Q//nd+(np.arange(nd)<Q%nd)
    assert quota.sum()==Q
   selected={p.site:{k:set() for k in 'OGDN'} for p in locations.itertuples()}
   for i in range(1,201):
    c,g,d,nominated=[lookup[i,k] for k in 'OGDN']
    if variant=='rural':standard[i]=c
    assert c==standard[i] and len(d)==len(g)==len(nominated)==Q and g|d|nominated<=c
    assert len(c)==int(tab.n_candidates.iloc[0])
    for place in locations.itertuples():
     for k in 'OGDN':
      if place.site in lookup[i,k]:selected[place.site][k].add(i)
    if not core:continue
    # Check all three selection rules using the same eligibility partition.
    active=np.array(sorted(c))
    base=np.ones(len(district),int);base[active]=0
    gap=(A@base==0)
    scores=J.T@(mass*gap[:,None])
    values=scores[:,-3:].sum(1)
    order=active[np.lexsort((active,-values[active]))]
    assert frozenset(order[:Q])==d
    grouped={}
    for j in order:grouped.setdefault(group[j],[]).append(j)
    by_group=sorted(grouped,key=lambda b:(-values[grouped[b][0]],b))
    joined=[j for b in by_group for j in grouped[b]]
    assert frozenset(joined[:Q])==g
    local=set()
    for r,k in enumerate(quota):
     v=scores[:,r]
     own=active[np.lexsort((active,-v[active]))][:k]
     local.update(own[v[own]>0])
    filled=local.union([j for j in order if j not in local][:Q-len(local)])
    assert filled==nominated,(key,i)
    walk=A.T@(urban*gap[:,None])
    for p in locations.itertuples():
     j=p.site
     if j not in c:continue
     home=district[j];place_scores=scores[:,home]
     rank=active[np.lexsort((active,-place_scores[active]))].tolist().index(j)+1
     assert (j in local)==any(scores[j,x]>0 and j in active[np.lexsort((active,-scores[active,x]))][:k] for x,k in enumerate(quota))
     cases.append(dict(city=city,entry=p.entry,site=j,label=p.label,rep=i,variant=variant,budget=Q,openings=B,
       G=int(j in g),D=int(j in d),N=int(j in nominated),quota=int(quota[home]),local=int(j in local),
       fill=int(j in nominated and j not in local),home_rank=rank,home_score=place_scores[j],score=values[j],
       home_cost=max(0,int(rank-quota[home])) if place_scores[j]>0 else None,
       individual_rank=order.tolist().index(j)+1,group_rank=joined.index(j)+1,square_sites=int(sizes[j]),
       walk=walk[j].sum(),alone=exclusive[j].sum(),rural=walk[j,0],town=walk[j,1],urban=walk[j,2],
       total_potential=potential[j].sum()))
   check.append(dict(city=city,variant=variant,partitions=len(standard),compared=len(standard)*3 if core else 0))
   for p in locations.itertuples():
    o,g,d,k=[selected[p.site][h] for h in 'OGDN']
    summary.append(dict(city=city,site=p.site,entry=p.entry,role=p.role,label=p.label,variant=variant,
     O=len(o),G=len(g),D=len(d),N=len(k),never=len(o-(g|d|k)),all=len(g&d&k),
     G_only_vs_D=len(g-d),D_only_vs_G=len(d-g),G_only_vs_N=len(g-k),N_only_vs_G=len(k-g),
     D_only_vs_N=len(d-k),N_only_vs_D=len(k-d)))
 df=pd.DataFrame(cases)
 order=['city','site','variant'];base=pd.DataFrame(summary)
 assert len(base)==7*len(variants)
 for key,a in df.groupby(order):
  ref=base.set_index(order).loc[key]
  assert len(a)==ref.O and a[['G','D','N']].sum().tolist()==[ref.G,ref.D,ref.N]
  assert (a['local']+a['fill']).equals(a['N'])
  assert (a.alone<=a.walk+1.e-6).all()
 for key,a in df.groupby(['city','site','rep']):
  assert len(a)==2
  for var in ['walk','alone','total_potential','rural','town','urban']:
   assert a[var].max()-a[var].min()<1.e-6
 for stem,frame in [('hunan_cases',df),('hunan_counts',base),('hunan_checks',pd.DataFrame(check))]:
  frame.to_csv(out/(stem+'.csv'),index=False,float_format='%.12g')
 print('Five Hunan entries and seven location links. Checked',sum(t['compared'] for t in check),'lists.')
if __name__=='__main__':
 build(Path(sys.argv[1]),Path(sys.argv[2]))
