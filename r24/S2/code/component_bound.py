"""Independent fixed-rate infeasibility test with integer upper rounding.

For a component serving one district only, tabulate its largest contribution
at each number of openings. For an omitted set X, the number missed equals
the total weight of rows whose candidate set is a subset of X. A subset-sum
transform computes this simultaneously for all omissions. Use integer weights
rounded up on the original input rows, and select an amount of service for
each district via a chain of marginal increments. Multi-district components
keep their full choices. This file does not use the rate optimiser or its data.
"""
from common import *
import sys,math
from collections import defaultdict

from ortools.sat.python import cp_model
def fixed_cut(A,columns,district,cutoff,K):
 weights=district.sum(1)
 assert (np.count_nonzero(district,axis=1)<=1).all()
 pool=set(columns)
 g=district.shape[1]
 scale=10**10
 target=np.floor((cutoff*district.sum(0)/100-1.e-7)*scale).astype(np.int64)
 # Build a bipartite connected component partition directly.
 rows={};owner={};amount={};graph=defaultdict(set)
 for t in np.flatnonzero(weights):
  avail=tuple(i for i in A.indices[A.indptr[t]:A.indptr[t+1]] if i in pool)
  if not avail:continue
  rows[t]=avail;owner[t]=int(district[t].argmax());amount[t]=math.ceil(weights[t]*scale)+1
  for j in avail:graph[j].add(t)
 seen=set();pure=[[0] for _ in range(g)]
 remain=[]
 for j in sorted(graph):
  if j in seen:continue
  component=set();origin=set();todo=[j]
  while todo:
   k=todo.pop()
   if k in component:continue
   component.add(k)
   for i in graph[k]-origin:
    origin.add(i)
    todo.extend(rows[i])
  seen|=component
  zone={owner[i] for i in origin}
  if len(zone)>1 or len(component)>20:
   remain.extend(sorted(origin));continue
  h=zone.pop();n=len(component)
  if n==1:curve=[0,sum(amount[i] for i in origin)]
  else:
   index={k:1<<u for u,k in enumerate(sorted(component))}
   missed=np.zeros(1<<n,dtype=np.int64)
   for t in origin:missed[sum(index[k] for k in rows[t])]+=amount[t]
   size=np.zeros(len(missed),dtype='i2')
   for pos in range(n):
    b=missed.reshape(-1,2,1<<pos);b[:,1]+=b[:,0]
    s=size.reshape(-1,2,1<<pos);s[:,1]=s[:,0]+1
   maximum=np.zeros(n+1,dtype=np.int64)
   np.maximum.at(maximum,n-size,missed[-1]-missed)
   curve=maximum.tolist()
  new=[0]*min(K+1,len(pure[h])+n)
  for u,x in enumerate(pure[h]):
   for v,y in enumerate(curve):
    if u+v<len(new):new[u+v]=max(new[u+v],x+y)
  pure[h]=new
 model=cp_model.CpModel()
 names={j:model.new_bool_var('') for j in sorted({v for t in remain for v in rows[t]})}
 units=list(names.values())
 credits=[[] for _ in range(g)]
 for h,b in enumerate(pure):
  previous=None
  for lo,hi in zip(b,b[1:]):
   if lo>=target[h]:break
   step=model.new_bool_var('');units.append(step)
   if previous is not None:model.add_implication(step,previous)
   assert hi>=lo
   credits[h].append(step*(hi-lo))
   previous=step
 for i in remain:
  use=[names[j] for j in rows[i]]
  if len(use)==1:y=use[0]
  else:
   y=model.new_bool_var('')
   model.add_bool_or(use).only_enforce_if(y)
  credits[owner[i]].append(amount[i]*y)
 for h,v in enumerate(credits):model.add(sum(v)>=int(target[h]))
 model.add(sum(units)<=K)
 model.minimize(sum(units))
 solve=cp_model.CpSolver()
 solve.parameters.random_seed=20261217;solve.parameters.num_workers=3
 solve.parameters.max_time_in_seconds=40.
 status=solve.solve(model)
 if status!=cp_model.INFEASIBLE:raise RuntimeError(('Fixed threshold could not be ruled out',solve.status_name(status)))
 return 'subset transform',np.nan
