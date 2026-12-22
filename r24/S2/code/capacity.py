"""How many openings, and how many previously unreviewed sites, restore a given objective?"""
from common import *
import warnings,math,time,sys
from scipy.optimize import milp,Bounds,LinearConstraint,linprog
from scipy.sparse import csr_matrix,vstack,hstack
from optimizer import Problem,TOL,PTOL,ids
from profiles import recover,ctx
def min_slots(g,goal,rate,sparse=True,menu=None,limit=None):
 if g.rate+PTOL<rate or g.total+TOL<goal or (sparse and g.ceiling[-3]+TOL<rate*g.denom[-3]/100):
  return None,'eligibility',None,None
 extra=-2 if sparse else -3
 coeff=g.w[:,:extra].T
 # Cover the same residents with a single selection across all objectives.
 obj=np.ones(g.n) if menu is None else np.logical_not(np.isin(g.sel,menu)).astype(float)
 constraint=csr_matrix(np.vstack([coeff,g.wgt]))
 mat=vstack([g.mat,hstack([csr_matrix((constraint.shape[0],g.n)),-constraint])],format='csr')
 cap=g.n if limit is None else limit
 hi=np.r_[cap,np.zeros(g.p),-rate*g.denom[:extra]/100+1e-7,-goal+1e-7]
 c=np.r_[obj,np.zeros(g.p)]
 fmt=LinearConstraint(mat,-np.inf,hi)
 # A loss in dual precision can accumulate over many fractional profile rows.
 # Recompute tightly without presolve before accepting a rounding certificate.
 lb=None
 for method,options in [('highs',{}),('highs-ds',{'presolve':False,'dual_feasibility_tolerance':1e-9,'primal_feasibility_tolerance':1e-9}),
     ('highs-ipm',{'presolve':False,'dual_feasibility_tolerance':1e-10,'primal_feasibility_tolerance':1e-10,'ipm_optimality_tolerance':1e-11})]:
  lp=linprog(c,A_ub=mat,b_ub=hi,bounds=(0.,1.),method=method,options=options)
  if not lp.success:
   if lp.status==2:break
   continue
  dv=np.maximum(0,-lp.ineqlin.marginals)
  bound=float(-dv@hi+np.minimum(0,c+dv@mat).sum())-1.e-7
  if 0<=lp.fun-bound+1.e-7<1e-4:
   lb=bound
   break
  print('Recheck LP bound',method,bound,lp.fun,flush=True)
 # If no checked LP bound is available, use the integer optimum alone.
 opt={'time_limit':60,'mip_rel_gap':0.,'mip_abs_gap':1e-7,'mip_feasibility_tolerance':1e-9}
 with warnings.catch_warnings():
  warnings.filterwarnings('ignore',message='Unrecognized options detected.*')
  for presolve in (True,False):
   sol=milp(c,integrality=g.integrality,bounds=Bounds(0.,1.),constraints=fmt,options={**opt,'presolve':presolve})
   if sol.success:break
   if sol.status==2 and not presolve:return None,'infeasible',lb,None
   if sol.status not in (2,4):raise RuntimeError((sol.message,lb))
 assert sol.success
 chosen=np.flatnonzero(sol.x[:g.n]>.5)
 cost=int(obj[chosen].sum())
 assert abs(sol.fun-cost)<1e-6
 assert lb is None or lb<=cost+1e-6
 old=g.k;g.k=cap
 try:s=g.check(chosen)
 finally:g.k=old
 assert s.total+TOL>=goal and s.rate+PTOL>=rate
 assert not sparse or s.sparse+PTOL>=rate
 proof='rounded LP' if lb is not None and math.ceil(lb)==cost else 'integer optimum'
 return cost,proof,lb,s
def run(city,spec='age'):
 f=read(city+'_'+spec+'_siting')
 d=recover(city if spec=='core' else city+'_'+spec)
 ref=f.query('menu=="O"').set_index('rep')
 pairs=[];meter=[]
 for i,c in ctx(city,d):
  r=ref.loc[i]
  pr=Problem(c,'O')
  needed,how,lower,v=min_slots(pr,r.total_required,r.rate_required)
  if r.positive_floor and c.den[-3]>0:
   assert (needed is not None and needed<=c.B)==r.guarantee,(i,needed,c.B,r.guarantee)
  meter.append(dict(city=city,scenario=spec,rep=i,district_requirement=r.rate_required,goal=r.total_required,positive=r.positive_floor,budget=c.B,
                    min_open=needed,extra_open=None if needed==None else max(0,needed-c.B),certificate=how,linear_bound=lower,selected=v.sites if v else '',
                    achieved_total=v.total if v else None,achieved_rate=v.rate if v else None,achieved_sparse=v.sparse if v else None))
  if needed is not None and r.positive_floor:
   for menu in ['D','G','N']:
    n,proof,bnd,a=min_slots(pr,r.total_required,r.rate_required,True,c.menus[menu],max(c.B,needed))
    assert n is not None
    pairs.append(dict(city=city,scenario=spec,rep=i,menu=menu,original_openings=c.B,permitted=max(c.B,needed),added_capacity=max(0,needed-c.B),min_substitutions=n,
                      linear_bound=bnd,certificate=proof,selected=a.sites))
  if i%10==0:
   print(i,round(time.monotonic()-start,1),flush=True)
   save(pd.DataFrame(meter),city+'_'+spec+'_capacity_partial',L)
   save(pd.DataFrame(pairs),city+'_'+spec+'_substitutions_partial',L)
 m=pd.DataFrame(meter);s=pd.DataFrame(pairs,columns=['city','scenario','rep','menu','original_openings','permitted','added_capacity','min_substitutions','linear_bound','certificate','selected'])
 if s.empty:s=pd.DataFrame(columns=s.columns)
 save(m,city+'_'+spec+'_capacity');save(s,city+'_'+spec+'_substitutions')
 print(m.groupby('certificate').size().to_dict())
 print(m[m.positive].extra_open.describe())
 if len(s):print(s.groupby('menu').min_substitutions.describe().round(2))
if __name__=='__main__':
 start=time.monotonic();run(*sys.argv[1:])
