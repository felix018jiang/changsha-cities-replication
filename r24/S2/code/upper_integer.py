"""Independent integer upper bounds by exact enumeration in small connected components.

The test asks whether any selection could improve a reported bound. For each
nonnegative coefficient round upwards and relax the nonzero threshold. An
infeasible integer problem rules out a strict improvement in the original
problem. Always evaluate a witness again in unrounded weights.
"""
from common import *
from scipy.sparse.csgraph import connected_components
from collections import defaultdict
from time import monotonic
import sys,math

from ortools.sat.python import cp_model
from independent_bound import BetterPlan

def cells(A,cols,benefit,scale):
 # Collapse exactly equal sets of feasible providers, with the same catchment union.
 z=A[:,cols].tocsr();z.sort_indices()
 amounts=np.ceil(benefit*scale).astype(np.int64)+(benefit>0)
 grouped=defaultdict(lambda:np.zeros(benefit.shape[1],np.int64))
 for i in np.flatnonzero(np.diff(z.indptr)):
  grouped[tuple(z.indices[z.indptr[i]:z.indptr[i+1]])]+=amounts[i]
 _,component=connected_components(z.T@z,directed=False)
 structure=defaultdict(dict)
 for row,a in grouped.items():structure[component[row[0]]][row]=a
 return structure

def enumerate_patterns(group,vertices,q):
 n=len(vertices)
 idx={site:1<<j for j,site in enumerate(vertices)}
 missed=np.zeros((1<<n,q),np.int64)
 count=np.zeros(1<<n,np.int16)
 for ids,w in group.items():missed[sum(idx[v] for v in ids)]+=w
 for h in range(n):
  x=missed.reshape(-1,2,1<<h,q);x[:,1]+=x[:,0]
  a=count.reshape(-1,2,1<<h);a[:,1]=a[:,0]+1
 # A row is missed exactly when every available site serving it is omitted.
 return missed[-1]-missed[::-1],count

def solve(A,columns,weights,demands,K,seconds=20.,workers=2,scale=10**8,progress=False):
 start=monotonic()
 keep=demands>1.e-7
 goals=np.floor((demands[keep]-1.e-7)*scale).astype(np.int64)
 credit=weights[:,keep]
 assert (credit>=0).all()
 cols=sorted(columns)
 members=cells(A,cols,credit,scale)
 q=len(goals)
 m=cp_model.CpModel()
 terms=[[] for _ in range(q)];values=[];units=[]
 def add(weight,cost,key):
  y=m.new_bool_var('')
  for j in np.flatnonzero(weight):terms[j].append(int(weight[j])*y)
  if cost:units.append(cost*y)
  if key:values.append((y,key))
  return y
 pure=defaultdict(list)
 for group in members.values():
  vertices=sorted(set().union(*group))
  n=len(vertices)
  # Option tables are exact. Retain incomparable packages separately.
  if n<=11:
   scores,count=enumerate_patterns(group,vertices,q)
   columns_active=np.flatnonzero(scores[-1]>0)
   if not len(columns_active):continue
   if all((scores[:,j]==scores[:,columns_active[0]]).all() for j in columns_active):
    single=scores[:,columns_active[0]]
    choices=[0]
    for cost in range(1,min(K,n)+1):
     idx=np.flatnonzero(count==cost)
     choices.append(idx[np.argmax(single[idx])])
    pure[tuple(columns_active)].append([(int(single[y]),tuple(v for j,v in enumerate(vertices) if (1<<j)&y)) for y in choices])
    continue
   if n<=8:
    kept=[];choices=[]
    for cost in range(1,min(K,n)+1):
     for row in np.flatnonzero(count==cost):
      if any(np.all(v>=scores[row]) for v in kept):continue
      kept.append(scores[row])
      chosen=tuple(v for j,v in enumerate(vertices) if (1<<j)&row)
      choices.append(add(scores[row],cost,chosen))
    if len(choices)>1:m.add_at_most_one(choices)
    continue
  x={v:add(np.zeros(q),1,(v,)) for v in vertices}
  for row,wt in group.items():
   if len(row)==1:
    for j in np.flatnonzero(wt):terms[j].append(int(wt[j])*x[row[0]])
   else:
    y=add(wt,0,())
    m.add_bool_or([x[h] for h in row]).only_enforce_if(y)
 curves=[]
 for columns_active,parts in pure.items():
  ans=[(0,())]
  for part in parts:
   nxt=[(-1,()) for _ in range(min(K+1,len(ans)+len(part)-1))]
   for j,(x1,a1) in enumerate(ans):
    for l,(x2,a2) in enumerate(part[:len(nxt)-j]):
     if x1+x2>nxt[j+l][0]:nxt[j+l]=(x1+x2,a1+a2)
   ans=nxt
  vars=[]
  for (v,_),(w,_) in zip(ans,ans[1:]):
   assert w>=v
   mass=np.zeros(q,np.int64);mass[list(columns_active)]=w-v
   u=add(mass,1,())
   if vars:m.add_implication(u,vars[-1])
   vars.append(u)
  curves.append((vars,ans))
 if progress:print('build',len(members),len(pure),len(units),round(monotonic()-start,3),flush=True)
 for row,target in zip(terms,goals):m.add(sum(row)>=int(target))
 m.add(sum(units)<=K)
 m.minimize(sum(units))
 solver=cp_model.CpSolver()
 solver.parameters.random_seed=20261217
 solver.parameters.num_workers=workers
 solver.parameters.max_time_in_seconds=float(seconds)
 rc=solver.solve(m)
 if rc==cp_model.INFEASIBLE:return 'integer upper',np.nan
 if rc in (cp_model.OPTIMAL,cp_model.FEASIBLE):
  plan=set(v for y,vs in values if solver.value(y) for v in vs)
  for variables,options in curves:
   h=sum(solver.value(u) for u in variables)
   plan.update(options[h][1])
  subset=tuple(sorted(cols[j] for j in plan))
  assert len(subset)<=K
  served=A[:,subset].getnnz(axis=1)>0
  result=credit[served].sum(0)
  if (result>=demands[keep]-1.e-7).all():raise BetterPlan(subset,('Better integer witness',result-demands[keep]))
  if scale<10**10:return solve(A,columns,weights,demands,K,seconds,workers,scale*100)
  raise RuntimeError('Near-tie. Refine the grid tolerance before assigning a certificate.')
 raise RuntimeError((solver.status_name(rc),len(units),len(members)))
