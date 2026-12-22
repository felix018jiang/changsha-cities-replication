"""Public comparison of uniform and settlement-specific walking allowances.
Headline model distances remain unchanged. Re-evaluate both baseline demand and admissions.
"""
from common import *
from check_portable import verify,close,decode
from upper_integer import solve
from independent_bound import one
from scipy.sparse import load_npz
from time import monotonic
import sys
FIELDS=['rural','rural960fixed','rural960']
def compare(city):
 start=monotonic()
 public=V/'profiles' if (V/'profiles').is_dir() else D/'profiles'
 pool=[];checked=[];benefits={};inputs=[];frames={}
 for spec in FIELDS:
  key=city+'_'+spec
  z=np.load(public/(key+'.npz'))
  Wt=z['mass']
  x=load_npz(public/(key+'_cover.npz'));j=load_npz(public/(key+'_air.npz'))
  assert x.shape==j.shape
  totals=Wt.sum(0)
  for tag,m in [('walk',x),('score',j)]:
   n=m.getnnz(axis=1)
   a=Wt[n>0].sum(0);b=Wt[n==1].sum(0)
   benefits[spec,tag]=a
   pool.append(dict(city=city,scenario=spec,distance=tag,all_older=totals[-3:].sum(),all_covered=a[-3:].sum(),older_rural=totals[-3],
    covered_rural=a[-3],sole_rural=b[-3],rural_pct=100*a[-3]/totals[-3],rural_sole_pct=float(prop(b[-3],a[-3]))))
  data=read(key+'_siting',dtype={'list_code':str}).set_index(['rep','menu']).sort_index()
  frames[spec]=data
  if spec=='rural':continue
  assert (data.gap_sparse<=frames['rural'].gap_sparse+5.e-5).all()
  for col in ('gap_dense','gap_middle'):
   np.testing.assert_allclose(data[col],frames['rural'][col],atol=5e-5,rtol=1.e-10)
  if spec=='rural960':
   alt=frames['rural960fixed']
   for col in ('denominator','rate_required','total_required','pool_sparse','gap_sparse','pool_dense','pool_middle'):
    np.testing.assert_allclose(data[col],alt[col],atol=5e-5 if col!='rate_required' else 3.e-7,rtol=1.e-10)
   assert data.loc[(slice(None),'O'),'guarantee'].equals(alt.loc[(slice(None),'O'),'guarantee'])
   assert (data.positive_floor==alt.positive_floor).all()
  rate_witness=read(key+'_rate_witness',dtype={'selected':str}).set_index('rep')
  def visit(rep,choices,A,w,den,target,B,from_set,attained):
   T=target.total_required;f=target.rate_required
   by=w[:,:-3];allw=w[:,-3:].sum(1);joint=np.column_stack([w[:,:-2],allw])
   real=attained(rate_witness.loc[rep,'selected'],'O')
   close(real.district,2*f,4e-7)
   def audit(k,purpose,mass,goal):
    anysite=from_set(tuple(sorted(choices[k])))
    threshold=goal>1.e-7
    up=mass[anysite.freq>0].sum(0)
    if (up[threshold]+1.e-6<goal[threshold]).any():method='reach ceiling'
    else:
     try:method,_=solve(A,choices[k],mass,goal,B,seconds=15.)
     except RuntimeError:method,_=one(A,choices[k],mass,goal,B)
    checked.append(dict(city=city,scenario=spec,rep=rep,menu=k,test=purpose,method=method))
   if spec=='rural960fixed':
    audit('O','total',allw[:,None],np.r_[target.total_at_open_max+1.e-4])
    audit('O','district',np.column_stack([by,allw]),np.r_[den[:-3]*(2*f+1.e-6)/100.,0.])
   if not target.positive_floor:return
   for k in ('G','D','N','O'):
    row=data.loc[rep,k]
    if not row.joint:audit(k,'two failed',np.column_stack([by,allw]),np.r_[den[:-3]*f/100.,T])
    elif not row.guarantee:audit(k,'three failed',joint,np.r_[den[:-2]*f/100.,T])
   if rep%50==0:print(city,spec,rep,round(monotonic()-start,2),flush=True)
  verify(city,spec,callback=visit)
 for k in ('walk','score'):
  old=benefits['rural',k];first=benefits['rural960fixed',k];later=benefits['rural960',k]
  np.testing.assert_allclose(old[-2:],later[-2:],atol=1e-5)
  np.testing.assert_allclose(first,old if k=='score' else later,atol=1e-5)
  assert old[-3]<=later[-3]+1e-6
 for tag,before,after in [('walk only','rural','rural960fixed'),('also scores','rural960fixed','rural960'),('both','rural','rural960')]:
  for k in ('G','D','N','O'):
   x,y=[frames[key].xs(k,level='menu') for key in (before,after)]
   paired=x.positive_floor&y.positive_floor
   a=x[paired];b=y[paired]
   rec=dict(city=city,change=tag,menu=k,old_positive=x.positive_floor.sum(),new_positive=y.positive_floor.sum(),
      paired=paired.sum(),old_demand=x.gap_sparse.median(),new_demand=y.gap_sparse.median(),old_success=(x.positive_floor&x.guarantee).sum(),
      new_success=(y.positive_floor&y.guarantee).sum(),old_joint=(x.positive_floor&x.joint).sum(),new_joint=(y.positive_floor&y.joint).sum(),
      gained=(~a.guarantee&b.guarantee).sum(),lost=(a.guarantee&~b.guarantee).sum(),retained=(a.guarantee&b.guarantee).sum(),
      changed=(x.list_code!=y.list_code).sum(),median_edits=np.median([len(set(decode(a1))-set(decode(b1))) for a1,b1 in zip(x.list_code,y.list_code)]))
   if k=='O':assert rec['changed']==0
   inputs.append(rec)
 for tag,items in [('coverage',pool),('changes',inputs),('checks',checked)]:
  save(pd.DataFrame(items),city+'_policy_'+tag)
 dump(dict(city=city,upper_tests=len(checked),comparisons=len(inputs),profiles=3),V/(city+'_policy.json'))
 print(pd.DataFrame(inputs).query("menu in ['N','O']")[['change','menu','old_positive','new_positive','old_success','new_success','gained','lost']].to_string(index=False))
if __name__=='__main__':
 for name in sys.argv[1:] or list(META):compare(name)
