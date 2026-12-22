"""Test the all-municipal-elderly population condition on the 400-circle objective."""
from common import *
from withdrawals import data,context,groups,splits,BUDGET
from population_screen import minimize,cuts,summarise,ids
def run():
 x=data()
 scores=read('Circles_market_population').set_index('location')
 prior=read('withdrawal_cases').query("menu=='open'").set_index(['rep','promise'])
 rural=read('smod_weights',D).rural.to_numpy()
 runs=[]
 for i,held in splits():
  if not i:continue
  c=context(x,held)
  slots=np.flatnonzero(held)
  h,den=groups(c)
  use=(x.foot.getnnz(axis=1)>0)&(c.z>0)
  coat=x.foot[use][:,held]
  assert h.shape[1]==coat.shape[0]
  rweights=rural[use]
  rden=rural[c.z>0].sum()
  for promise,tag in [('two','district_half'),('rural','rural_half')]:
   t=prior.loc[i,promise]
   success=bool(t.positive and t.feasible)
   mat=np.column_stack([h.T,rweights]) if promise=='rural' else h.T
   weights=np.column_stack([mat,h.sum(0)])
   levels=np.r_[den,rden] if promise=='rural' else den
   required=np.r_[levels*t.rate/100,t.target]
   for method in ('walk','direct'):
    old=-1
    for k in cuts:
     mask=scores[method].values[slots]<k
     vals=dict(city='Circles',rep=i,standard=promise,metric=method,threshold=k,positive=t.positive,initial=success,
       eligible=int((~mask).sum()),offers=len(slots),K=BUDGET,target=t.target,rate=t.rate)
     if success:
      sel=minimize(coat,weights,required,BUDGET,mask)
      waived=mask[sel].sum()
      assert waived>=old
      old=waived
      hit=coat[:,sel].getnnz(axis=1)>0
      value=h[:,hit].sum(1)
      vals.update(selected=ids(slots[sel]),exceptions=waived,actual=value.sum(),
       district=100*(value/den).min(),rural=100*rweights[hit].sum()/rden)
     runs.append(vals)
  if i%40==0:print(i,'/ 200',flush=True)
 raw=pd.DataFrame(runs)
 save(raw,'Circles_market_cases')
 report=summarise(raw)
 save(report,'Circles_market_totals')
 print(report.query('threshold==800').to_string(index=False))
if __name__=='__main__':run()
