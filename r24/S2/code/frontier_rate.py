"""Joint maximin by district and origin group, conditional on 90% of open total.
Every reported value has a portfolio, and an upper bound from the MIP search or
the ceiling of an individual group. Percentage points. Incomplete bounds are kept.
"""
from frontier import *
import argparse
GAP=2.e-6
def optimum(p,goal,open_rate,timeout=3):
 t=time.monotonic()
 high=min(open_rate,p.rate,float(prop(p.ceiling[-3],p.denom[-3])))
 a=p.solve()
 def report(v,ub,proof):
  y=min(v.rate,v.sparse) if v is not None else np.nan
  elapsed=time.monotonic()-t
  if v is not None:
   assert v.total+TOL>=goal and y<=ub+GAP,(y,ub)
  return dict(rate=y,upper=ub,proof=proof,success=v is not None,ceiling=high,
   complete=bool(v is None or ub-y<=GAP),selected=v.sites if v is not None else '',
   district=v.rate if v is not None else None,settlement=v.sparse if v is not None else None,
   total=v.total if v is not None else None,maximum=a.total,elapsed=elapsed)
 if a.total+TOL<goal:return report(None,np.nan,'total impossible')
 if min(a.rate,a.sparse)+1.e-10>=high:return report(a,high,'ceiling')
 extra=p.order(True)
 # A unit is a percentage point. Use rows scaled in units of population.
 lhs=p.w[:,:-2]
 den=p.denom[:-2]
 z=hstack([csr_matrix((len(den),p.n)),csr_matrix(-lhs.T),csr_matrix(den[:,None]/100)])
 base=vstack([p.mat,extra],format='csr')
 matrix=vstack([hstack([base,csr_matrix((base.shape[0],1))]),z,csr_matrix(np.r_[np.zeros(p.n),-p.wgt,0.][None,:])],format='csr')
 bounds=np.r_[p.k,np.zeros(matrix.shape[0]-2),-goal+1.e-7]
 obj=np.r_[np.zeros(p.n+p.p),-1.]
 upper=np.r_[np.ones(p.n+p.p),high+1.e-7]
 ints=np.r_[p.integrality,0]
 opt={'time_limit':timeout,'mip_rel_gap':0.,'mip_abs_gap':1e-7,'mip_feasibility_tolerance':1e-9,'primal_feasibility_tolerance':1e-9}
 with warnings.catch_warnings():
  warnings.filterwarnings('ignore',message='Unrecognized options detected.*')
  for presolve in (True,False):
   r=milp(obj,integrality=ints,bounds=Bounds(0.,upper),constraints=LinearConstraint(matrix,-np.inf,bounds),options={**opt,'presolve':presolve})
   if r.status in (0,1):break
  if r.status not in (0,1):raise RuntimeError((r.message,a.total,goal))
 best=a
 if r.x is not None:
  v=p.check(np.flatnonzero(r.x[:p.n]>.5))
  assert v.total+TOL>=goal
  assert min(v.rate,v.sparse)+GAP>=-r.fun
  if min(v.rate,v.sparse)>min(a.rate,a.sparse):best=v
 bound=high
 if r.mip_dual_bound is not None:bound=min(high,-r.mip_dual_bound)
 if r.success:
  assert abs(min(best.rate,best.sparse)+r.fun)<GAP
  return report(best,bound,'integer')
 return report(best,bound,'interval')
def run(city,subset,n=200,timeout=3,start=1,repeat=False,trial=False):
 assert subset in ('walk','rural')
 t=time.monotonic()
 stem=city+'_'+subset+'_frontier'
 src=L if trial else R
 short=L/(stem+('_test' if trial else '')+'.partial')
 final=src/(stem+('_test' if trial else '')+'.csv')
 fields={'selected':str,'list_code':str}
 rows=[]
 completed={}
 if repeat or start>1:
  old=pd.read_csv(short if short.exists() else final,dtype=fields)
  completed={(k['rep'],k['menu']):k for k in old.to_dict('records')}
 for i,c,q,slots,a in paired(city,subset):
  if i>n:break
  for k in ('G','D','N','O','SD','SN','RN'):
   prev=completed.get((i,k))
   if prev is not None and (i<start or (repeat and prev['complete'])):
    rows.append(prev);continue
   p=Problem(c,k)
   v=optimum(p,a.total_required,a.rate_at_open_maximin,timeout)
   if prev is not None and not prev['complete']:
    u=min(v['upper'],prev['upper'])
    if v['rate']<prev['rate']:v={j:prev[j] for j in v}
    v['upper']=u
    assert v['upper']+GAP>=v['rate']
    v['complete']=v['upper']-v['rate']<=GAP
   rows.append(dict(city=city,scenario=subset,rep=i,menu=k,openings=c.B,review=len(c.menus[k]),nominal=q,slots=slots,reference=a.rate_at_open_maximin,target=a.total_required,list_code=ids(c.candidates[c.menus[k]]),**v))
  if i%5==0:
   z=pd.DataFrame(rows)
   print(city,subset,i,'intervals',sum(~z.complete),'elapsed',round(time.monotonic()-t,1),flush=True)
   dest=short.with_suffix('.write');z.to_csv(dest,index=False,float_format='%.14g');dest.replace(short)
 frame=pd.DataFrame(rows)
 assert len(frame)==n*7 and not frame.duplicated(['rep','menu']).any()
 frame.to_csv(final,index=False,float_format='%.14g')
 print(frame.groupby('menu').agg(valid=('success','sum'),complete=('complete','sum'),med=('rate','median'),hi=('upper','median'),max_time=('elapsed','max')).round(6).to_string())
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('city');p.add_argument('scenario',nargs='+')
 p.add_argument('--start',type=int,default=1);p.add_argument('--timeout',type=float,default=3)
 p.add_argument('--trial',type=int,default=None);p.add_argument('--repeat',action='store_true')
 a=p.parse_args()
 for spec in a.scenario:run(a.city,spec,n=a.trial or 200,start=a.start,timeout=a.timeout,repeat=a.repeat,trial=a.trial is not None)
