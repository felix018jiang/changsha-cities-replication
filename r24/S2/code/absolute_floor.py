"""Common district and rural improvement per thousand previously unreached older residents."""
from common import *
import sys
levels=[.1,.25,.5,1,2,5,10,20]
def run(city):
 a=read(city+'_rural_frontier')
 assert len(a)==1400 and a.complete.all() and a.success.eq(a.rate.notna()).all()
 tests=read(city+'_transfer_losses').query('standard=="rural_half"')
 assert len(tests)==len(a)
 rows=[];curve=[];paired=[]
 for menu,b in a.groupby('menu'):
  b=b.sort_values('rep').reset_index(drop=True)
  ok=tests[tests.menu==menu].sort_values('rep').reset_index(drop=True)
  assert np.array_equal(b.rep,ok.rep) and b.rep.tolist()==list(range(1,201))
  np.testing.assert_allclose(b.target,ok.target,atol=.00004,rtol=0)
  np.testing.assert_allclose(b.reference/2,ok.rate,atol=.0000003,rtol=0)
  assert b.loc[b.success,'upper'].notna().all() and (b.loc[b.success,'upper']>=b.loc[b.success,'rate']-2.e-6).all()
  lo=10*b.rate.fillna(-1).values;hi=np.maximum(lo,10*b.upper.fillna(-1).values)
  live=ok.positive.values
  value=ok.initial.eq(True).values & live
  assert (lo[~b.success]<0).all()
  rel=5*b.reference.values
  assert not ((hi+3.e-6<rel)&value).any() and not ((lo>rel+3.e-6)&live&~value).any()
  def kth(x):
   v=np.sort(x)[::-1][99]
   return np.nan if v<0 else v
  head=dict(city=city,menu=menu,partitions=200,total=int(b.success.sum()),zero=int((lo==0).sum()),
         positive=int(live.sum()),relative=int(value.sum()),relative_mid=float(np.median(rel[live])) if live.any() else np.nan,
         attainable_mid=float(np.median(lo[b.success])) if b.success.any() else np.nan,
         half_lower=kth(lo),half_upper=kth(hi))
  rows.append(head)
  for j,target in enumerate(levels):
   keep=lo>=target
   maybe=hi>=target
   assert not (keep&~maybe).any()
   curve.append(dict(city=city,menu=menu,level=target,permitted=keep.sum(),possible=maybe.sum(),
       uncertain=(maybe&~keep).sum(),positive_at_level=(keep&live).sum(),
       both=(keep&value).sum(),relative_only=(value&~keep).sum(),absolute_only=(keep&~value).sum(),
       neither=(~keep&~value).sum()))
  for i in range(len(b)):
   paired.append(dict(city=city,menu=menu,rep=i+1,target=b.target.iloc[i],
     relative=rel[i],positive=live[i],relative_pass=value[i] if live[i] else None,
     success=bool(b.success[i]),lo=lo[i] if b.success[i] else None,hi=hi[i] if b.success[i] else None))
 for k,records in [('levels',curve),('summary',rows),('ranges',paired)]:
  save(pd.DataFrame(records),city+'_absolute_'+k)
 summary=pd.DataFrame(rows).set_index('menu')
 counts=pd.DataFrame(curve)
 print(city,'unresolved absolute comparisons',counts.uncertain.sum())
 print(summary[['relative_mid','relative','half_lower']].join(counts.pivot(index='menu',columns='level',values='permitted')).round(3).to_string())
if __name__=='__main__':
 for city in sys.argv[1:] or META:run(city)
