"""Rebuild county rankings, retain invitation counts, and certify failures on unaggregated demand."""
from common import *
from scipy.sparse import load_npz
from check_portable import decode,close
from independent_bound import one
from time import monotonic
def run():
 start=monotonic()
 root=V/'profiles' if (V/'profiles').exists() else D/'profiles'
 stem='Nanchang_rural'
 z=np.load(root/(stem+'.npz'));home=z['district']
 assert str(z['labels'][8]) in ('360124','D09')
 mass=z['mass'];n=len(home)
 A=load_npz(root/(stem+'_cover.npz')).astype(int)
 J=load_npz(root/(stem+'_air.npz')).astype(int)
 data=read('Jinxian_experiments',dtype={s:str for s in ['eligible','review','selected']})
 s=read('Jinxian_scores').set_index(['rep','site']).sort_index()
 assert len(data)==2200+len(s) and s.index.is_unique
 b=read(stem+'_frontier',dtype={'list_code':str}).set_index(['rep','menu'])
 c=read('Nanchang_transfer_losses').query('standard=="rural_half" and menu=="SD"').set_index('rep')
 result=[];tested=0
 for i in range(1,201):
  x=data[data.rep==i]
  candidates=np.array(decode(b.loc[(i,'O')].list_code))
  prior=set(decode(b.loc[(i,'SD')].list_code))
  county=candidates[home[candidates]==8]
  assert len(county) in [5,6] and len(candidates)==135 and len(prior)==74
  assert not prior.intersection(county) and len(x)==len(county)+11
  base=np.ones(n,dtype=int);base[candidates]=0
  new=mass*(A@base==0)[:,None]
  measure=np.c_[new[:,:-2],new[:,:-3].sum(1)]
  goal=c.loc[i]
  demands=measure.sum(0)*goal.rate/100
  demands[-1]=goal.target
  scores=J.T@measure
  walk=A.T@measure[:,8]
  assert set(np.flatnonzero(walk>0)).issubset(np.flatnonzero(home==8))
  cards=int(np.floor(.5+74*measure[:,-2].sum()/measure[:,-1].sum()))
  first=candidates[np.argsort(-scores[candidates,-2],kind='stable')]
  reserve=first[scores[first,-2]>0][:cards]
  left=np.setdiff1d(candidates,reserve)
  rank=left[np.argsort(-scores[left,-1],kind='stable')][:74-len(reserve)]
  assert (set(rank)|set(reserve))==prior
  assert set(s.loc[i].index)==set(county)
  for j in county:
   row=s.loc[i,j];assert row.total_score<row.lowest_filled and row.rural_score<row.lowest_reserved
   for v,r in zip([row.walk_county,row.air_county,row.total_score,row.rural_score,row.lowest_reserved,row.lowest_filled],
       [walk[j],scores[j,8],scores[j,-1],scores[j,-2],scores[reserve[-1],-2],scores[rank[-1],-1]]):close(v,r)
  assert set(x[x.method=='Flexible'].omitted)==set(county)|{-1}
  for kind in ['Direct','Walk']:assert set(x[x.method==kind].added)=={1,2,3,4,len(county)}
  failed={}
  for row in x.itertuples():
   allow=set(decode(row.eligible));keep=set(decode(row.review));choice=set(decode(row.selected))
   assert set(reserve)<=keep<=allow and len(keep)==74 and len(choice)<=22 and choice<=keep
   assert len(county)==row.county and len(reserve)==row.reserved
   assert row.county_reviewed==len(keep-prior) and row.county_selected==len(choice-prior)
   close(goal.rate,row.rate);close(goal.target,row.target)
   if row.method=='Flexible':
    assert allow==(prior|set(county))-{row.omitted}
   else:
    values=scores[:,8] if row.method=='Direct' else walk
    selected=county[np.argsort(-values[county],kind='stable')][:row.added]
    assert row.omitted==-1 and keep==allow==(prior-set(rank[-row.added:]))|set(selected)
   assert row.feasible==bool(choice)
   if choice:
    weights=measure[A[:,sorted(choice)].sum(1).A1>0].sum(0)
    assert np.all(weights+3.e-5>=demands)
    how,bound='plan',None
   else:
    key=tuple(sorted(allow))
    if key not in failed:failed[key]=one(A,allow,measure,demands,22)
    how,bound=failed[key]
   result.append(dict(rep=i,rule=row.method,k=row.added,absent=row.omitted,check=how,bound=bound))
   tested+=1
  if i%40==0:print(i,tested,round(monotonic()-start,2),flush=True)
 summary=read('Jinxian_summary',dtype={'added':str})
 for row in summary.itertuples():
  y=data[data.method==row.method]
  if row.method.startswith('Flexible after'):
   counted=200-data.loc[(data.omitted>=0)&~data.feasible,'rep'].nunique()
  elif row.method=='Flexible':counted=y[y.omitted==-1].feasible.sum()
  elif row.added=='all':counted=y[y.added>=5].feasible.sum()
  else:counted=y[y.added==int(row.added)].feasible.sum()
  assert row.initial==counted and row.n==200
 assert tested==len(data)
 save(pd.DataFrame(result),'Jinxian_checks')
 print(tested,'county assessments verified')
if __name__=='__main__':run()
