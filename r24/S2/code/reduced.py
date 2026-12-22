"""Certified maximin fallback. Combine components that only cover a single district.

Connected components are defined by sharing at least one uncovered profile.
For a local component, exhaustively solve the coverage curve by number opened.
Across independent components in one district, a finite knapsack convolution
gives the best union at any cost. Replacing that district's pure components by
this curve is exact for the univariate district objective. Mixed components
retain their original union constraints. Always recheck on the original rows.
"""
import sys,math,time
from common import *
from scipy.sparse.csgraph import connected_components
from scipy.sparse import csr_matrix
from collections import defaultdict
from functools import lru_cache

from ortools.sat.python import cp_model
@lru_cache(None)
def bits(n):
 z=np.arange(1<<n,dtype='i4')
 return ((z[:,None]>>np.arange(n))&1).astype(bool),np.array([int(i).bit_count() for i in z])
def reduce_problem(p,max_component=14):
 n,labs=connected_components(p.incidence.T@p.incidence,directed=False)
 d=len(p.denom)-3
 # Each row has at least one incident site and all its sites share one component.
 owner=labs[p.incidence.indices[p.incidence.indptr[:-1]]]
 area=p.w[:,:-3]
 keep=np.ones(p.n,dtype=bool)
 curves=[[ (0.,()) ] for _ in range(d)]
 bysize=np.bincount(labs)
 counts=np.bincount(owner)
 rr=np.argsort(owner,kind='stable');cc=np.argsort(labs,kind='stable')
 rs=np.cumsum(np.r_[0,counts]);cs=np.cumsum(np.r_[0,bysize])
 # Singletons require no submatrix or pattern enumeration.
 for j in range(n):
  if bysize[j]>90:continue
  rows=rr[rs[j]:rs[j+1]];choice=cc[cs[j]:cs[j+1]]
  dist=area[rows].sum(axis=0);jj=np.flatnonzero(dist>0)
  if len(jj)!=1:continue
  k=jj[0]
  if bysize[j]==1:local=[(0.,()),(dist[k],(int(choice[0]),))]
  elif bysize[j]>max_component:
   # For larger pure components use the original binary coverage model
   # at each integer budget until reaching the absolute district ceiling.
   from scipy.optimize import milp,Bounds,LinearConstraint
   from scipy.sparse import eye,hstack,vstack
   block=p.incidence[rows][:,choice].astype(float);m,l=block.shape
   mat=vstack([hstack([-block,eye(m)]),np.r_[np.ones(l),np.zeros(m)][None,:]],format='csr')
   local=[(0.,())]
   for budget in range(1,min(l,p.k)+1):
    obj=np.r_[np.zeros(l),-area[rows,k]]
    sol=milp(obj,bounds=Bounds(0.,1.),integrality=np.r_[np.ones(l),np.zeros(m)],constraints=LinearConstraint(mat,-np.inf,np.r_[np.zeros(m),budget]),options={'mip_rel_gap':0.,'time_limit':3})
    if not sol.success:break
    ix=np.flatnonzero(sol.x[:l]>.5)
    if len(ix)<budget:
     ix=np.r_[ix,np.flatnonzero(sol.x[:l]<=.5)[:budget-len(ix)]]
    got=area[rows[block[:,ix].getnnz(axis=1)>0],k].sum()
    assert abs(got+sol.fun)<1e-6
    local.append((got,tuple(choice[ix])))
    if got>p.rate*p.denom[k]/100+1.e-7 or got>=dist[k]:break
   if not sol.success:continue
  else:
   y,q=bits(len(choice))
   reach=p.incidence[rows][:,choice].toarray()
   vals=(y@reach.T)@area[rows,k]
   local=[]
   for t in range(min(len(choice),p.k)+1):
    ix=np.flatnonzero(q==t)
    r=ix[vals[ix].argmax()]
    local.append((float(vals[r]),tuple(choice[y[r]])))
  keep[choice]=False
  old=curves[k];cur=[(-np.inf,()) for _ in range(min(p.k+1,len(old)+len(local)-1))]
  for u,(x,c) in enumerate(old):
   for v,(z,e) in enumerate(local):
    if u+v>=len(cur):break
    if x+z>cur[u+v][0]:cur[u+v]=(x+z,c+e)
  # Never need more pure sites once reaching even the pooled upper rate.
  while len(cur)>1 and cur[-2][0]>=p.rate*p.denom[k]/100+1e-7:cur.pop()
  curves[k]=cur
 for curve in curves:
  assert np.all(np.diff([a for a,b in curve])>=-1e-7)
  assert all(len(b)==q for q,(a,b) in enumerate(curve))
 rest=np.flatnonzero(keep)
 return curves,rest,np.flatnonzero(keep[p.incidence.indices[p.incidence.indptr[:-1]]])
def maximin_reduced(p,timeout=90,cores=4,show=False,hint=None):
 if p.rate<=1.e-12:return p.check([])
 start=time.monotonic();curves,keep,rows=reduce_problem(p)
 model=cp_model.CpModel()
 scale=10**10
 # A nonnegative upward rounding of each contribution produces an attainable upper bound.
 cap=math.ceil(p.rate*scale)+p.p+p.n+1
 ratio=model.new_int_var(0,cap,'rate')
 costs=[];gx=[[] for _ in curves];index=[]
 def put(j,weight,z):
  if weight<0:assert weight>=-1e-7;weight=0.
  if weight>0:gx[j].append(z*math.ceil(weight*100*scale/p.denom[j]))
 for j,curve in enumerate(curves):
  chain=[]
  for (prev,_),(val,site) in zip(curve[:-1],curve[1:]):
   t=model.new_bool_var('rank')
   if chain:model.add(chain[-1]>=t)
   chain.append(t);costs.append(t);put(j,val-prev,t)
  index.append(chain)
 variables={i:model.new_bool_var('site') for i in keep}
 costs+=list(variables.values())
 model.add(sum(costs)<=p.k)
 for r in rows:
  js=p.incidence.indices[p.incidence.indptr[r]:p.incidence.indptr[r+1]]
  if len(js)==1:z=variables[js[0]]
  else:
   z=model.new_bool_var('covered')
   model.add(sum(variables[i] for i in js)>=z)
  for j in np.flatnonzero(p.w[r,:-3]):put(j,p.w[r,j],z)
 for group in gx:model.add(sum(group)>=ratio)
 if hint is not None:
  guess=p.check(hint)
  model.add(ratio>=int(np.floor(guess.rate*scale))-1)
  for i,var in variables.items():model.add_hint(var,int(i in hint))
 model.maximize(ratio)
 solver=cp_model.CpSolver();solver.parameters.num_workers=cores
 solver.parameters.max_time_in_seconds=timeout;solver.parameters.random_seed=20261217
 status=solver.solve(model)
 if status not in (cp_model.OPTIMAL,cp_model.FEASIBLE):raise RuntimeError(solver.status_name(status))
 chosen=[i for i,x in variables.items() if solver.value(x)]
 for j,curve in enumerate(curves):
  q=sum(solver.value(x) for x in index[j])
  chosen+=list(curve[q][1])
 v=p.check(chosen)
 ceiling=min(p.rate,solver.best_objective_bound/scale)
 if show:print('component bound',p.n,len(keep),len(costs),v.rate,ceiling,round(time.monotonic()-start,3),flush=True)
 if not -1.e-9<=ceiling-v.rate<=2.e-7:raise RuntimeError(('Unresolved rate',v.rate,ceiling))
 return v
