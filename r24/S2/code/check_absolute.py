"""Check the conditional per-thousand curve using identified portfolios and the bound register."""
from common import *
from check_portable import verify,decode,close
from collections import defaultdict
import sys
def run(city):
 prefix=city+'_absolute_'
 summary=read(prefix+'summary').set_index('menu')
 levels=read(prefix+'levels')
 detail=read(prefix+'ranges').set_index(['rep','menu'])
 f=read(city+'_rural_frontier',dtype={'list_code':str,'selected':str}).set_index(['rep','menu'])
 b=read(city+'_rural_bounds_checked')
 b=b[b.comparison.isin(['common rate','below total'])].set_index(['rep','menu'])
 q=read(city+'_transfer_losses').query('standard=="rural_half"').set_index(['rep','menu'])
 assert len(f)==len(detail)==len(q)==len(b)==1400
 assert all(x.index.is_unique for x in [f,detail,b,q,summary])
 records={};results=defaultdict(list)
 def check(rep,choices,A,weights,den,target,B,from_set,attained):
  goal=.90*target.total_at_open_max
  relative=target.rate_at_open_maximin*5
  for key in summary.index:
   idx=rep,key
   r=f.loc[idx];x=detail.loc[idx];y=q.loc[idx];proof=b.loc[idx]
   assert set(decode(r.list_code))==choices[key] and proof.check!='unresolved'
   assert y.positive==x.positive and bool(y.positive)==bool(target.positive_floor)
   assert pd.isna(x.relative_pass) and not x.positive or (x.positive and x.relative_pass==y.initial)
   close(x.target,goal);close(x.relative,relative,1e-6)
   if r.success:
    assert proof.comparison=='common rate'
    win=decode(r.selected)
    assert set(win)<=choices[key] and len(win)<=B
    v=weights[np.asarray(A[:,list(win)].getnnz(axis=1))>0].sum(0)
    assert v[:-3].sum()>=goal-4e-5
    rate=float(np.min(1000*v[:-2]/den[:-2]))
    close(x.lo,rate,1e-7)
    assert x.lo<=x.hi<=x.lo+5.1e-6
    assert bool(x.success)
    close(x.hi,max(rate,10*r.upper),1e-7)
   else:
    assert not x.success and pd.isna(x.lo) and pd.isna(x.hi)
    assert proof.comparison=='below total'
    rate=-1.
   results[key].append((rate,float(x.hi) if x.success else -1.,relative,x.positive,x.relative_pass==True))
 verify(city,'rural',callback=check)
 assert len(results)==len(summary)==7 and len(levels)==56
 for key,rows in results.items():
  s=summary.loc[key]
  assert len(rows)==s.partitions==200
  assert s.total==sum(t[0]>=0 for t in rows) and s.zero==sum(t[0]==0 for t in rows)
  assert s.positive==sum(t[3] for t in rows) and s.relative==sum(t[4] for t in rows)
  if s.positive:close(s.relative_mid,np.median([t[2] for t in rows if t[3]]))
  for j,bnd in enumerate(['half_lower','half_upper']):
   v=sorted([t[j] for t in rows])[-100]
   close(s[bnd],v if v>=0 else np.nan,1e-7)
  curve=levels[levels.menu==key].sort_values('level')
  assert curve.level.tolist()==[.1,.25,.5,1.,2.,5.,10.,20.] and curve.permitted.is_monotonic_decreasing
  for l in curve.itertuples():
   counts=np.zeros((2,2),int)
   hi=0
   for v,upper,_,live,relative in rows:
    counts[int(relative),int(v>=l.level)]+=1
    hi+=int(upper>=l.level)
   assert counts.ravel().tolist()==[l.neither,l.absolute_only,l.relative_only,l.both]
   assert l.possible==hi and l.permitted==counts[:,1].sum() and l.uncertain==hi-l.permitted
   assert l.positive_at_level==sum(t[0]>=l.level and t[3] for t in rows)
  records[key]=dict(city=city,rule=key,selections=s.total,comparisons=len(rows)*len(curve),uncertain=curve.uncertain.sum())
 save(pd.DataFrame(records.values()),prefix+'checks')
 print(city,'checked 11200 absolute thresholds, unresolved',levels.uncertain.sum())
if __name__=='__main__':
 for city in sys.argv[1:] or META:run(city)
