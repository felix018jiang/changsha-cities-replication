"""Verify the same-coverage comparison directly from the S1 data."""
from common import *
from check_portable import close,decode
from check_stability import matrix
from independent_bound import one
def check():
 score=read('Circles_market_population')
 panel=read('common_population',dtype={'selected':str})
 s=read('registry_720',OLD/'data',keep_default_na=False,dtype={'foot':str})
 districts=read('targets',OLD/'data').district.tolist()
 loc=read('areas',OLD/'data').set_index('circle').loc[s.circle,'district'].map(districts.index).values
 A=matrix(s.foot,566)
 prior=read('matched_stability',dtype={'list_code':str}).query('menu=="open" and promise=="two"').set_index('rep')
 z=(s[['care','park','day','meal']].sum(axis=1)==0).to_numpy()
 meal=s.meal.eq(0).to_numpy()
 assert len(panel)==1600 and not panel.duplicated(['rep','population','method','criterion']).any()
 reviews=[]
 for k,p in panel.groupby('population'):
  base=read(k+'_sequence').query("menu=='O' and form=='common'").set_index('rep')
  ceiling=read(k+'_ceilings').set_index('rep')
  for i,q in p.groupby('rep'):
   original=base.loc[i];pool=set(decode(prior.loc[i,'list_code']))
   fixed=np.ones(566,int);fixed[list(pool)]=0
   people=s.weight.to_numpy()*(z if k=='Z' else meal)*(A@fixed==0)
   region=np.column_stack([people*(loc==t) for t in range(7)])
   for r in q.itertuples():
    menu={j for j in pool if score.at[j,r.method]>=800}
    assert len(menu)==r.n and r.positive==original.positive
    assert r.old_positive==(ceiling.loc[i,'old_rate']>1.e-7)
    both=r.criterion=='both'
    assert r.original==(not both or bool(original.initial))
    target=.9*ceiling.loc[i,'total']
    minimum=.5*ceiling.loc[i,'rate'] if both else 0
    close(r.required,target);close(r.minimum,minimum)
    W=np.column_stack([region,people])
    levels=np.r_[region.sum(0)*minimum/100,target]
    if r.passed:
     selected=decode(r.selected)
     assert r.original and len(selected)<=46 and set(selected)<=menu
     mask=A[:,selected].getnnz(axis=1)>0
     assert (W[mask].sum(0)+4.e-5>=levels).all()
     proof='portfolio'
    else:proof=one(A,menu,W,levels,46)[0]
    reviews.append(dict(rep=i,population=k,method=r.method,criterion=r.criterion,proof=proof))
 summary=read('common_population_summary')
 assert len(summary)==8
 for v in summary.itertuples():
  b=panel[(panel.population==v.population)&panel.positive&(panel.method==v.method)&(panel.criterion==v.criterion)]
  assert v.group_n==len(b) and v.before==b.original.sum() and v.after==b.passed.sum()
 records=pd.DataFrame(reviews);save(records,'common_population_checks')
 print(len(records),records.proof.value_counts().to_dict())
if __name__=='__main__':check()
