"""Check how common the two cases are under the five fixed municipal experiments.
Calculate exposure once over the full spatial register. Keep baseline and candidate states distinct.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.sparse import load_npz
import sys
s2,observed,out=map(Path,sys.argv[1:])
data=s2/'data'/'profiles'
roster=pd.read_csv(s2/'results'/'municipal_sample.csv')
comparisons=pd.read_csv(observed/'hunan_counts.csv')
estimates=pd.read_csv(observed/'hunan_cases.csv')
special=pd.read_csv(Path(__file__).resolve().parents[1]/'data/sole_water.csv')
records=[];totals=[];periods=[];series=[]
for info in roster.itertuples():
 city=info.city;n=info.locations
 prior=None;exposure=None;tab={};state={}
 for version,tag in [('direct','rural'),('network','ruralroadscore')]:
  key=city+'_'+tag
  with np.load(data/(key+'.npz')) as z:
   mass=z['mass'][:,-3:]
  M=load_npz(data/(key+'_cover.npz')).tocsr()
  assert M.has_canonical_format and (M.data==1).all() and M.shape==(len(mass),n)
  only=np.diff(M.indptr)==1
  if version=='direct':
   exposure=M.T@(mass*only[:,None])
  else:
   # Alternative compression of exactly the same walking links. Assign each origin once.
   temp=np.zeros((n,3))
   for i in np.where(only)[0]:
    temp[M.indices[M.indptr[i]]]+=mass[i]
   np.testing.assert_allclose(exposure,temp,atol=1.e-6,rtol=1.e-10)
  choices=pd.read_csv(s2/'results'/(key+'_siting.csv'))
  assert len(choices)==800 and not choices.duplicated(['rep','menu']).any()
  masks={k:np.zeros((200,n),dtype=bool) for k in 'OGDN'}
  for row in choices.itertuples():
   ids=list(map(int,row.list_code.split()))
   assert len(ids)==len(set(ids))==row.n_reviewed and min(ids)>=0 and max(ids)<n and 1<=row.rep<=200
   masks[row.menu][row.rep-1,ids]=True
  have=masks['O']
  if prior is None:prior=have
  else:assert np.array_equal(have,prior)
  assert (have.sum(axis=1)==info.candidates).all() and (have.sum(axis=0)>0).all()
  masks['any']=masks['G']|masks['D']|masks['N']
  assert not (masks['any']&~have).any()
  for k,u in masks.items():tab[version+'_'+k]=u.sum(axis=0)
  state[version]=masks
  for r in comparisons[(comparisons.city==city)&(comparisons.variant==tag)].itertuples():
   for k in 'OGDN':assert getattr(r,k)==masks[k][:,r.site].sum()
   y=estimates[(estimates.city==city)&(estimates.variant==tag)&(estimates.site==r.site)]
   np.testing.assert_allclose(y.alone,exposure[r.site].sum(),atol=1.e-6)
 water=np.zeros(n)
 for q in special[special.city==city].itertuples():water[q.site]=q.water
 assert np.all(water<=exposure[:,1]+1.e-6)
 town=np.maximum(0,exposure[:,1]-water)
 sole=exposure.sum(1)>0
 def by_class(use):
  y=exposure[use].sum(0)
  return dict(sites=int(use.sum()),people=float(y.sum()),rural=y[0],town=town[use].sum(),urban=y[2],water=water[use].sum())
 for ver,masks in state.items():
  oc=masks['O'];any0=masks['any']
  assert (oc.sum(0)>=50).all() and oc[:100].any(0).all() and oc[100:].any(0).all()
  half1=sole&~any0[:100].any(0)
  half2=sole&~any0[100:].any(0)
  fifty=sole&~(any0&(np.cumsum(oc,axis=0)<=50)).any(0)
  for period,z in [('all',sole),('never',half1&half2),('first50',fifty),('early',half1),('late',half2),('early_only',half1&~half2),('late_only',half2&~half1)]:
   periods.append(dict(city=city,version=ver,period=period,**by_class(z)))
  # Do not combine unrelated partitions across cities.
  for k in ['G','D','N','any']:
   for band,weights in [('rural',exposure[:,0]),('town',town),('urban',exposure[:,2]),('all',exposure.sum(axis=1))]:
    den=oc@weights;missed=(oc&~masks[k])@weights
    good=den>0;frac=missed[good]/den[good]*100
    assert (frac>=0).all() and (frac<100.000001).all()
    series.append(dict(city=city,version=ver,rule=k,group=band,defined=good.sum(),low=frac.min(),median=np.median(frac),high=frac.max(),median_mass=np.median(den[good])))
 miss=tab['direct_any']==0
 miss2=tab['network_any']==0
 for j in range(n):
  item=dict(city=city,site=j,rural=exposure[j,0],middle=exposure[j,1],town=town[j],water=water[j],urban=exposure[j,2],alone=exposure[j].sum())
  item.update({name:q[j] for name,q in tab.items()})
  records.append(item)
 by={'sole':sole,'direct':sole&miss,'network':sole&miss2,'both_never':sole&miss&miss2,
     'enter_network':sole&miss&~miss2,'exit_network':sole&miss2&~miss}
 for method in ['direct','network']:
  for k in 'GDN':
   by[method+'_'+k]=sole&(tab[method+'_'+k]==0)
 for key,q in by.items():
  totals.append(dict(city=city,test=key,**by_class(q)))
assert len(records)==2051
df=pd.DataFrame(records);r=pd.DataFrame(totals)
for stem,f in [('sole_sites',df),('sole_counts',r),('sole_periods',pd.DataFrame(periods)),('sole_ranges',pd.DataFrame(series))]:
 f.to_csv(out/(stem+'.csv'),index=False,float_format='%.12g')
print('Single options. Places with an exclusive catchment and places missed in every candidate appearance')
print(r.pivot(index='city',columns='test',values='sites')[['sole','direct','network','both_never','enter_network','exit_network']].to_string())
