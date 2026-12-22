"""Integer upper certificate for the maximin rate, with exact decimal bounds checked post solve."""
import sys,time,math
from common import *

from ortools.sat.python import cp_model
def maximin_cp(p,timeout=30,show=False,cores=4):
 scale=10**10
 t=time.monotonic(); model=cp_model.CpModel()
 x=[model.new_bool_var('') for v in range(p.n)]
 model.add(sum(x)<=p.k)
 ratio=model.new_int_var(0,math.ceil(p.rate*scale)+p.p+1,'rate')
 grp=[[] for _ in p.denom[:-3]]
 for i,w in enumerate(p.w[:,:-3]):
  idx=p.incidence.indices[p.incidence.indptr[i]:p.incidence.indptr[i+1]]
  if len(idx)==1:y=x[idx[0]]
  else:
   y=model.new_bool_var('')
   model.add(sum(x[j] for j in idx)>=y)
  for j in np.flatnonzero(w):grp[j].append(y*math.ceil(w[j]*100*scale/p.denom[j]))
 for group in grp:model.add(sum(group)>=ratio)
 pairs=p.order().tocoo()
 for u,v in zip(pairs.col[pairs.data<0],pairs.col[pairs.data>0]):model.add(x[u]>=x[v])
 model.maximize(ratio)
 solver=cp_model.CpSolver()
 solver.parameters.num_workers=cores; solver.parameters.max_time_in_seconds=timeout
 solver.parameters.random_seed=20261217
 status=solver.solve(model)
 if status not in (cp_model.OPTIMAL,cp_model.FEASIBLE):raise RuntimeError(solver.status_name(status))
 sol=p.check([j for j,v in enumerate(x) if solver.value(v)])
 ub=solver.best_objective_bound/scale
 if show:print(status,sol.rate,ub,round(time.monotonic()-t,2))
 if not -1.e-9<=ub-sol.rate<=2e-7:raise RuntimeError(('CP not proved',sol.rate,ub))
 return sol

