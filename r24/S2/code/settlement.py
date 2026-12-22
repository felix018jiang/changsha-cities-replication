"""Cross an administrative floor with a settlement floor on the original Changsha opportunity profiles."""
from common import *
import sys,time
sys.path.insert(0,str(OLD/'code'))
from design import data,context,splits,BUDGET,TOL
from extensions import menus,groups
def run(stem='settlement'):
 anchor=read('joint_benchmarks',OLD/'results').query("series=='filled'").set_index('rep')
 denframe=read(stem+'_weights',D)
 stale=data();out=[];started=time.monotonic()
 assert len(denframe)==len(stale.pop)
 for rep,held in splits():
  if rep==0:continue
  c=context(stale,held);masks=menus(c,c.cap)
  h,den=groups(c)
  orig=anchor.loc[rep]
  rate=orig.required_rate
  val=orig.required_total
  floors=list(zip(h,rate*den/100))+[(c.w,val)]
  useful=(stale.foot.getnnz(axis=1)>0)&(c.z>0)
  np.testing.assert_array_equal(stale.pop[useful],c.w)
  for subset in denframe.columns[1:]:
   w0=denframe[subset].to_numpy()
   w=w0[useful]
   total=w0[c.z>0].sum()
   assert total>0
   for label in ['grouped','addresses','nominated','open']:
    mask=masks[label];eligible=c.model.reach(np.flatnonzero(mask))
    joint=bool(orig[label+'_joint']); ceiling=w[eligible].sum()
    info=dict(rep=rep,layer=subset,menu=label,trade=orig.higher_B_total_lower_floor,threshold=rate,total_t=val,den=total,reviewed_ceiling=ceiling,coverage_ceiling=100*ceiling/total,original=joint)
    low=hi=np.nan;low_set=hi_set=''
    if joint:
     def fit(sign):
      js,reach,score=c.model.solve(BUDGET,mask,floor=floors,score=sign*w)
      assert c.w[reach].sum()+TOL>=val and np.all(h@reach.astype(float)+TOL>=rate*den/100)
      assert abs(score-sign*w[reach].sum())<TOL
      return float(w[reach].sum()),' '.join(map(str,np.flatnonzero(held)[js]))
     hi,hi_set=fit(1)
     if not ceiling:low=hi;low_set=hi_set
     else:low,low_set=fit(-1)
     assert low<=hi+TOL and hi<=ceiling+TOL
    state='original_infeasible' if not joint else 'zero_floor' if rate<=1.e-7 else 'assured' if low+TOL>=rate*total/100 else 'optional' if hi+TOL>=rate*total/100 else 'list' if ceiling+TOL<rate*total/100 else 'portfolio'
    info.update(minimum=low,maximum=hi,min_pct=100*low/total,max_pct=100*hi/total,extra_possible=bool(joint and hi+TOL>=rate*total/100),state=state,minimum_sites=low_set,maximum_sites=hi_set)
    out.append(info)
  if rep%20==0:print(rep,round(time.monotonic()-started,1),flush=True)
 z=pd.DataFrame(out);save(z,stem+'_joint')
 summary=z.groupby(['layer','menu','state']).size().unstack(fill_value=0).reset_index()
 save(summary,stem+'_summary')
 print(summary.to_string(index=False))
if __name__=='__main__':
 run('smod' if 'smod' in sys.argv else 'ranked' if 'ranked' in sys.argv else 'settlement')
