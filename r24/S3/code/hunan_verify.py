"""Verify mandatory openings independently by subtracting the forced contribution.
S2 contains the network profiles, reference scores, nominations and verification engine.
"""
from pathlib import Path
import sys
import pandas as pd
import numpy as np
from scipy.sparse import load_npz
src,study,out=map(Path,sys.argv[1:])
sys.path.insert(0,str(src/'code'))
from independent_bound import one
home=Path(__file__).resolve().parents[1]
def table(key):return pd.read_csv(src/'results'/(key+'.csv'))
def parse(v):return set(map(int,v.split()))
def check_lists():
 # Independent of the scoring code. Count membership from S2 result tables.
 ids=pd.read_csv(home/'data/hunan_links.csv')
 a=pd.read_csv(study/'hunan_counts.csv').set_index(['city','site','variant'])
 b=pd.read_csv(study/'hunan_cases.csv').set_index(['city','site','variant','rep'])
 assert a.index.is_unique and b.index.is_unique
 n=0
 for city,d in ids.groupby('city'):
  for key in a.index.get_level_values(2).unique():
   r=table(city+'_'+key+'_siting').set_index(['rep','menu'])
   sets=r.list_code.map(parse)
   for label in d.itertuples():
    j=label.site
    found={k:{i for i in range(1,201) if j in sets.at[(i,k)]} for k in 'OGDN'}
    z=a.loc[city,j,key];assert z.label==label.label
    assert [int(z[k]) for k in 'OGDN']==[len(found[k]) for k in 'OGDN']
    if key in ['rural','ruralroadscore']:
     for i in found['O']:
      h=b.loc[city,j,key,i]
      n+=1
      for k in 'GDN':assert h[k]==int(i in found[k])
 assert n==len(b)
def spot(v):
 city=v.city;j=v.site
 main=table(city+'_rural_siting').set_index(['rep','menu'])
 walk=table(city+'_ruralroadscore_siting').set_index(['rep','menu'])
 original=table(city+'_transfer_losses').set_index(['rep','standard','menu'])
 common=table(city+'_absolute_ranges').set_index(['rep','menu'])
 sub=pd.read_csv(study/'hunan_plans.csv',keep_default_na=False)
 d=sub[sub.city.eq(city)]
 assert d.site.eq(j).all() and set(d.menu)=={'Walk','N','O'}
 assert not d.duplicated(['rep','menu','target']).any()
 base=src/'data'/'profiles'
 with np.load(base/(city+'_rural.npz')) as z:
  w=z['mass'];n=len(z['district'])
 a=load_npz(base/(city+'_rural_cover.npz')).tocsr()
 col=a[:,[j]].toarray().ravel().astype(bool)
 assert col.any() and np.diff(a.indptr)[col].max()==1
 records=[]
 reps={i for i in range(1,201) if j in parse(main.at[(i,'O'),'list_code'])}
 assert set(d.rep)==reps
 for rep,q in d.groupby('rep'):
  ref=main.loc[rep,'O'];K=int(ref.openings)
  goals={'Common':(.002,True)}
  if ref.positive_floor:goals.update(District=(ref.rate_required/100,False),Local=(ref.rate_required/100,True))
  assert set(zip(q.menu,q.target))=={(k,g) for k in ['Walk','N','O'] for g in goals}
  openpool=parse(ref.list_code)
  incumbent=sorted(set(range(n))-openpool)
  unserved=a[:,incumbent].getnnz(axis=1)==0
  W=np.column_stack([w[:,:-3],w[:,-3],w[:,:-3].sum(axis=1)])*unserved[:,None]
  req_total=ref.total_required
  for g in q.itertuples():
   pool=parse(walk.at[(rep,'N'),'list_code']) if g.menu=='Walk' else parse(main.at[(rep,g.menu),'list_code'])
   assert g.listed==int(j in pool) and len(pool)==g.reviews and g.openings==K<g.reviews
   rate,rural=goals[g.target]
   assert abs(g.percent/100-rate)<1.e-8 and abs(req_total-g.total)<2.e-5
   target=W.sum(axis=0)*rate
   if not rural:target[-2]=0.
   target[-1]=req_total
   for cond in ('include','exclude'):
    fixed=cond=='include'
    sol=getattr(g,'selection_'+cond)
    plan=parse(sol)
    yes=getattr(g,cond)
    assert len(plan)==len(sol.split()) and yes==int(bool(plan))
    if plan:
     assert j in plan if fixed else j not in plan
     assert len(plan)<=K and plan-{j}<=pool
     if j not in pool and fixed:assert len(pool-plan)>0
     gain=W[a[:,sorted(plan)].getnnz(axis=1)>0].sum(0)
     assert np.all(gain>=target-2.e-5)
     test='Selection'
    else:
     use=~col if fixed else np.ones(len(col),bool)
     w0=W*use[:,None]
     demand=np.maximum(0.,target-W[~use].sum(0))
     assert demand.max()>1.e-6
     test=one(a,pool-{j},w0,demand,K-int(fixed))[0]
    records.append(dict(city=city,target=g.target,condition=cond,method=test))
   assert g.available==g.include*g.listed and g.original==max(g.available,g.exclude)
   assert g.one_exchange==g.include*(1-g.listed)
   if g.menu!='Walk':
    if g.target=='Common':
     r=common.loc[rep,g.menu]
     expect=int(r.success and r.lo>=2.)
    else:
     k='district_half' if g.target=='District' else 'rural_half'
     expect=int(original.at[(rep,k,g.menu),'initial'])
    assert g.original==expect,(city,rep,g.menu,g.target)
   if g.menu=='Walk' and g.target=='Local':
    # The ruralroadscore experiment stores district feasibility and the rural result separately.
    assert abs(walk.loc[(rep,'N'),'total_required']-g.total)<3.e-5
  for key,group in q.groupby('target'):
   anysite=group.loc[group.menu=='O'].iloc[0]
   assert group.include.max()==anysite.include and group.exclude.max()==anysite.exclude
 return records
check_lists()
sites=pd.read_csv(home/'data/hunan_links.csv').query('role=="Main"')
tests=pd.DataFrame([r for p in sites.itertuples() for r in spot(p)])
tests.groupby(['city','target','condition','method']).size().reset_index(name='rows').to_csv(out/'hunan_certificates.csv',index=False)
x=pd.read_csv(study/'hunan_plans.csv')
assert 2*len(x)==len(tests)
x['essential']=x.available*(1-x.exclude)
x['either']=x.available*x.exclude
x['can_restore']=x.include*(1-x.original)
x['new_option']=x.include*x.exclude*(1-x.listed)
g=['city','site','target','menu']
counts=['listed','original','available','exclude','include','essential','either','one_exchange','can_restore','new_option']
s=x.groupby(g)[counts].sum().reset_index()
s['partitions']=x.groupby(g).size().values
s.to_csv(out/'hunan_summary.csv',index=False)
print('Confirmed',len(tests),'opening and exclusion cases.')

