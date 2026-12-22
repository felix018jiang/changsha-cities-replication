"""Exact single-plan tests with independent verification of the realised union, after screening."""
from common import *
import warnings,time
from scipy.sparse import hstack,vstack,eye,csr_matrix
from scipy.optimize import milp,Bounds,LinearConstraint
from types import SimpleNamespace
from functools import lru_cache

PTOL=2e-7
TOL=3e-5
def ids(a):return ' '.join(map(str,sorted(a)))
class Problem:
 def __init__(self,c,menu):
  take=np.asarray(c.menus[menu])
  A=c.mat[:,take]; nonempty=A.getnnz(axis=0)>0
  self.sel=take[nonempty];self.link=c.mat[:,self.sel];self.c=c
  ok=(self.link.getnnz(axis=1)>0)
  self.ceiling=c.mass[ok].sum(0)
  self.total=self.ceiling[-3:].sum()
  self.rate=np.min(100*self.ceiling[:-3]/c.den[:-3])
  self.w=c.mass[ok];self.incidence=self.link[ok].tocsr()
  self.wgt=self.w[:,-3:].sum(1)
  self.p,self.n=self.incidence.shape
  self.k=min(c.B,self.n)
  self.denom=c.den
  if not np.all(self.denom[:-3]>0):raise ValueError('District with no uncovered weight')
  self.mat=vstack([csr_matrix(np.r_[np.ones(self.n),np.zeros(self.p)][None,:]),
         hstack([-self.incidence.astype('f8'),eye(self.p,format='csr')])],format='csr')
  self.integrality=np.r_[np.ones(self.n),np.zeros(self.p)]
  self.active=np.flatnonzero(ok)
  self.states={}
 def order(self,sparse=False):
  # A cheaper solution exists with identical district and total capacities or better
  # whenever an otherwise isolated, single-district address is exchanged for a larger one.
  # With an extra floor on sparse settlements, order only addresses serving no sparse weight.
  mass=self.incidence.T@self.w
  eligible=((mass[:,:-3]>0).sum(1)==1)&(self.incidence.T@(np.diff(self.incidence.indptr)>1).astype(float)==0)
  if sparse:eligible &= mass[:,-3]==0
  first=[];second=[]
  for j,x in enumerate(mass[:,:-3].T):
   group=np.flatnonzero(eligible&(x>0))
   chain=group[np.argsort(-x[group],kind='stable')]
   first.extend(chain[:-1]);second.extend(chain[1:])
  m=len(first)
  return csr_matrix((np.tile([-1.,1.],m),(np.repeat(np.arange(m),2),np.column_stack([first,second]).astype(int).ravel())),shape=(m,self.n+self.p))
 def check(self,choice):
  assert len(choice)<=self.k and len(np.unique(choice))==len(choice)
  chosen=self.sel[np.asarray(choice,dtype=int)]
  if len(chosen):
   reached=np.asarray(self.c.mat[:,chosen].getnnz(axis=1)>0)
  else:reached=np.zeros(len(self.c.mass),bool)
  z=self.c.mass[reached].sum(0)
  x=self.c.candidates[chosen]
  return SimpleNamespace(reached=z,total=z[-3:].sum(),sites=ids(x),rate=(100*z[:-3]/self.denom[:-3]).min(),sparse=float(prop(z[-3],self.denom[-3])))
 def solve(self,mode='total',floor=0.,sparse=False):
  # Every outcome uses the same opening set to check every active constraint.
  flag=(mode,round(float(floor),12),sparse)
  if flag in self.states:return self.states[flag]
  out=self.call(mode,float(floor),sparse);self.states[flag]=out
  return out
 def district_presence(self):
  # A zero objective has no relative MIP gap. With fewer openings than districts,
  # enumerate the unions of district sets instead of relying on a zero optimum.
  n=len(self.denom)-3
  if self.k>=n:return self.rate>0.
  a=(self.incidence.T@self.w[:,:-3])>0
  codes={sum(1<<int(j) for j in np.flatnonzero(row)) for row in a}
  hit={0}
  for i in range(self.k):
   hit|={x|y for x in hit for y in codes}
   if (1<<n)-1 in hit:return True
  return False
 def call(self,mode,floor,sparse):
  assert mode in ['total','rate']
  if floor>self.rate+PTOL or (sparse and self.ceiling[-3]+TOL<self.denom[-3]*floor/100):return None
  if self.k>=self.n:return self.check(np.arange(self.n))
  fair=mode=='rate'
  if fair and (self.rate<=1.e-12 or not self.district_presence()):return self.check([])
  if mode=='total' and floor<=1.e-12:sparse=False
  extra=self.order(sparse) if mode=='rate' else csr_matrix((0,self.n+self.p))
  mat=vstack([self.mat,extra],format="csr")
  obj=np.r_[np.zeros(self.n),-self.wgt]
  ints=self.integrality
  bound=np.ones(len(ints))
  rhs=np.r_[self.k,np.zeros(self.p+extra.shape[0])]
  groups=self.w[:,:-2] if sparse else self.w[:,:-3]
  den=self.denom[:-2] if sparse else self.denom[:-3]
  zeros=csr_matrix((len(den),self.n))
  if fair:
   mat=vstack([hstack([mat,csr_matrix((mat.shape[0],1))]),hstack([zeros,csr_matrix(-groups.T),csr_matrix(den[:,None]/100)])],format='csr')
   obj=np.r_[np.zeros(len(ints)),-1.]
   rhs=np.r_[rhs,np.zeros(len(den))]
   bound=np.r_[bound,100.];ints=np.r_[ints,0]
  elif floor>1.e-12:
   mat=vstack([mat,hstack([zeros,csr_matrix(-groups.T)])],format='csr')
   rhs=np.r_[rhs,-den*floor/100+1.e-7]
  opt={'time_limit':.65 if fair else 75,'mip_rel_gap':0.,'mip_abs_gap':1e-8,'mip_feasibility_tolerance':1e-9,'primal_feasibility_tolerance':1e-9}
  with warnings.catch_warnings():
   warnings.filterwarnings('ignore',message='Unrecognized options detected.*')
   for presolve in [True,False]:
    res=milp(obj,integrality=ints,bounds=Bounds(np.zeros(len(ints)),bound),constraints=LinearConstraint(mat,np.full(len(rhs),-np.inf),rhs),options={**opt,'presolve':presolve})
    if res.success:break
    if res.status==2 and not presolve:return None
    if res.status==1 and fair:
     from reduced import maximin_reduced
     hint=None if res.x is None else np.flatnonzero(res.x[:self.n]>.5)
     try:return maximin_reduced(self,timeout=75,show=True,hint=hint)
     except RuntimeError as err:
      print('Change formulation',str(err),flush=True)
      from cpsat import maximin_cp
      return maximin_cp(self,timeout=240,show=True)
    if res.status not in [2,4]:raise RuntimeError(res.message)
  if not res.success:raise RuntimeError(res.message)
  x=np.flatnonzero(res.x[:self.n]>.5); solution=self.check(x)
  assert np.max(np.abs(res.x[:self.n]-np.rint(res.x[:self.n])))<1e-6
  assert abs((solution.rate if fair else solution.total)+res.fun)<(PTOL if fair else TOL),(solution.rate,solution.total,res.fun)
  assert res.mip_gap is None or res.mip_gap<1e-7,res.mip_gap
  assert solution.rate+PTOL>=floor
  if sparse:assert solution.sparse+PTOL>=floor
  return solution
 def best_rate(self,a):
  if a.rate+1e-11>=self.rate:return a.rate
  test=self.solve('rate')
  assert test is not None
  return test.rate
 def sparse_plan(self,pk,rate,goal):
  # Need one joint portfolio, not the maximum conditional on the extra floor.
  if pk.total+TOL<goal:return None,'base_failed',pk.total
  if pk.sparse+PTOL>=rate:return pk,'ordinary_witness',pk.total
  if self.ceiling[-3]+TOL<rate*self.denom[-3]/100:return None,'list',np.nan
  from scipy.optimize import linprog
  extra=self.w[:,:-2]
  m=vstack([self.mat,hstack([csr_matrix((extra.shape[1],self.n)),csr_matrix(-extra.T)])],format='csr')
  hi=np.r_[self.k,np.zeros(self.p),-rate*self.denom[:-2]/100+1e-7]
  obj=np.r_[np.zeros(self.n),self.wgt]
  lp=linprog(-obj,A_ub=m,b_ub=hi,bounds=(0,1),method='highs')
  cap=pk.total
  if lp.success:
   dual=np.maximum(0,-lp.ineqlin.marginals)
   # Any nonnegative dual vector gives a valid upper bound on 0<=x,y<=1.
   cap=min(cap,float(dual@hi+np.maximum(0,obj-dual@m).sum())+1e-5)
   if cap+TOL<goal:return None,'lp_bound',cap
  m=vstack([m,csr_matrix(-obj[None,:])],format='csr')
  hi=np.r_[hi,-goal+1e-6]
  opts={'time_limit':25,'mip_rel_gap':0.,'mip_feasibility_tolerance':1e-9,'primal_feasibility_tolerance':1e-9}
  with warnings.catch_warnings():
   warnings.filterwarnings('ignore',message='Unrecognized options detected.*')
   for pre in (True,False):
    out=milp(np.zeros(m.shape[1]),integrality=self.integrality,bounds=Bounds(0.,1.),constraints=LinearConstraint(m,np.full(len(hi),-np.inf),hi),options={**opts,'presolve':pre})
    if out.success:
     v=self.check(np.flatnonzero(out.x[:self.n]>.5))
     assert v.total+TOL>=goal and v.rate+PTOL>=rate and v.sparse+PTOL>=rate
     assert v.total<=cap+TOL
     return v,'integer_witness',cap
    if out.status==2 and not pre:return None,'mip_infeasible',cap
    if out.status not in [2,4]:raise RuntimeError('Extra floor '+out.message)
  raise RuntimeError('Unresolved extra floor')
 def at(self,a,f,sparse=False):
  if a.rate+1.e-10>=f and (not sparse or a.sparse+1e-10>=f):return a
  return self.solve(floor=f,sparse=sparse)
def outcomes(tag,city,i,c,levels=(.5,),all_rates=True,with_sparse=True):
 # Two open-list maxima are obtained separately before any shortlist is judged.
 full=Problem(c,'O')
 allmax=full.solve();rfull=full.best_rate(allmax)
 assert allmax.total>0
 for menu in c.menus:
  pr=full if menu=='O' else Problem(c,menu)
  a=allmax if menu=='O' else pr.solve()
  best=rfull if menu=='O' else pr.best_rate(a) if all_rates else np.nan
  own=pr.ceiling[-3:]
  assert a.total<=allmax.total+TOL
  if all_rates:assert best<=rfull+PTOL,(city,i,menu,best,rfull)
  av=full.ceiling[-3:]
  n_single=(c.mat.getnnz(axis=1)==1)
  single=c.mass[n_single,-3:].sum(axis=0)
  single_list=c.mass[n_single&(pr.link.getnnz(axis=1)>0),-3:].sum(axis=0)
  for mult in levels:
   rate=mult*rfull;pk=pr.at(a,rate)
   if pk is not None and all_rates:assert best+PTOL>=rate
   reached=pk.total if pk is not None else np.nan
   if pk is not None and with_sparse and c.den[-3]>0:
    plus,proof,cap=pr.sparse_plan(pk,rate,allmax.total*.9)
   else:plus,proof,cap=None,"unavailable",np.nan
   val=plus.total if plus is not None else np.nan
   threshold=allmax.total*.9
   state='list' if pr.rate+PTOL<rate else 'budget' if pk is None else 'total' if reached+TOL<threshold else 'joint'
   extra='original_failed' if state!='joint' else 'no_sparse_group' if c.den[-3]<=0 else 'joint_sparse' if val+TOL>=threshold else 'list_sparse' if own[0]+TOL<c.den[-3]*rate/100 else 'portfolio_sparse'
   info=dict(city=city,scenario=tag,rep=i,menu=menu,mult=mult,n_candidates=len(c.candidates),n_reviewed=len(c.menus[menu]),openings=c.B,
    nominated_slots=c.initial,total_at_open_max=allmax.total,rate_at_open_maximin=rfull,total_required=threshold,rate_required=rate,positive_floor=rate>1e-7,denominator=c.den[-3:].sum(),
    max_total=a.total,max_rate=best,rate_ceiling=pr.rate,list_weight=pr.total,
    max_at_floor=reached,total_fraction=100*reached/allmax.total,actual_rate=pk.rate if pk else np.nan,actual_sparse_rate=pk.sparse if pk else np.nan,
    state=state,joint=state=='joint',sparse_witness_total=val,sparse_proof=proof,sparse_bound=cap,sparse_status=extra,guarantee=extra=='joint_sparse')
   for k,lab in enumerate(['sparse','middle','dense']):
    for f,t in [('gap',c.den[-3:]),('pool',av),('list',own),('only',single),('only_kept',single_list)]:
     info[f+'_'+lab]=t[k]
    info['retained_'+lab]=float(prop(own[k],av[k]))
   info.update(list_code=ids(c.candidates[c.menus[menu]]),best_code=a.sites,solution_code=pk.sites if pk else '',extra_code=plus.sites if plus else '')
   yield info
