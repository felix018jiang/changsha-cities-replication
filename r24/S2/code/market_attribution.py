"""At 800 residents, isolate cost of total, district rate and the combination."""
from common import *
from population_screen import minimize,ids
from time import monotonic
import sys

def inputs(city):
 if city=='Circles':
  from withdrawals import data,context,groups,splits,BUDGET
  x=data()
  for i,held in splits():
   if i:
    c=context(x,held);h,den=groups(c)
    use=(x.foot.getnnz(axis=1)>0)&(c.z>0)
    yield i,np.flatnonzero(held),x.foot[use][:,held],h.T,den,BUDGET
 else:
  from frontier import paired
  for i,c,_,_,ref in paired(city,'rural'):
   yield i,c.candidates,c.mat,c.mass[:,:-3],c.den[:-3],c.B

def run(city):
 start=monotonic()
 score=read(city+'_market_population')
 base=read(city+'_market_cases').query('threshold==800').set_index(['rep','standard','metric'])
 ref,third=('two','rural') if city=='Circles' else ('district_half','rural_half')
 records=[]
 for i,pool,A,G,den,K in inputs(city):
  for metric in ['walk','direct']:
   z=base.loc[i,ref,metric]
   if not z.initial:continue
   t=base.loc[i,third,metric]
   banned=score[metric].values[pool]<800.
   weight=G.sum(1,keepdims=True)
   one=minimize(A,weight,np.array([z.target]),K,banned)
   district=minimize(A,G,den*z.rate/100,K,banned)
   ht=G[A[:,~banned].getnnz(axis=1)>0].sum(0)
   loss=int(banned[one].sum());area=int(banned[district].sum())
   joint=int(z.exceptions)
   assert max(loss,area)<=joint
   cost=t.exceptions-joint if t.initial else None
   assert cost is None or cost>=0
   records.append(dict(city=city,rep=i,metric=metric,K=K,needed_total=z.target,needed_rate=z.rate,
          total=loss,minimum=area,joint=joint,further=joint-max(loss,area),vs_total=joint-loss,
          zero_total=loss==0,zero_minimum=area==0,zero_both=joint==0,
          tradeoff=loss==0 and area==0 and joint>0,
          screened_total=ht.sum(),screened_rate=100*(ht/den).min(),
          with_rural=t.exceptions,additional_rural=cost,
          total_selection=ids(pool[one]),district_selection=ids(pool[district])))
 fields='city rep metric K needed_total needed_rate total minimum joint further vs_total zero_total zero_minimum zero_both tradeoff screened_total screened_rate with_rural additional_rural total_selection district_selection'.split()
 raw=pd.DataFrame(records,columns=fields)
 save(raw,city+'_market_parts')
 summary=[]
 for mode in ('walk','direct'):
  a=raw[raw.metric==mode];f=a.dropna(subset=['with_rural'])
  def med(t):return t.median() if len(t) else np.nan
  def val(x):return x.sum() if len(x) else 0
  summary.append(dict(city=city,metric=mode,n=len(a),total_only=val(a.zero_total),district_only=val(a.zero_minimum),joint=val(a.zero_both),
          total_without_joint=val(a.zero_total)-val(a.zero_both),tradeoff=val(a.tradeoff),
          total_ceiling=val(a.screened_total+3e-5<a.needed_total),district_ceiling=val(a.screened_rate+2e-7<a.needed_rate),
          increase=val(a.vs_total>0),extra=val(a.further>0),median_total=med(a.total),median_floor=med(a.minimum),median_joint=med(a.joint),
          median_delta=med(a.vs_total),rural_cases=len(f),before=val(f.zero_both),after=val(f.with_rural==0),changed=val(f.additional_rural>0),
          median_two=med(f.joint),median_three=med(f.with_rural),median_increase=med(f.additional_rural)))
 q=pd.DataFrame(summary);save(q,city+'_market_attribution')
 print(city,q.to_string(index=False),round(monotonic()-start,1),flush=True)
if __name__=='__main__':
 for city in sys.argv[1:]:run(city)
