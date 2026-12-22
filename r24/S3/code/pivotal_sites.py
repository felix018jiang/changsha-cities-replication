"""Test the changed sites separately when the matched and unmatched lists switch status."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import milp,Bounds,LinearConstraint
from scipy.sparse import hstack,vstack,csr_matrix,eye,load_npz
import sys,warnings
parent,results,outputs=map(Path,sys.argv[1:])
sys.path.insert(0,str(parent/'code'))
from rural_districts import unique
from independent_bound import one
def items(s):return set(map(int,str(s).split())) if pd.notna(s) else set()
def choose(A,slots,W,goal,K):
 cols=np.array(sorted(slots))
 gain=(A[:,cols].getnnz(axis=1)>0)
 ceiling=W[gain].sum(0)
 if (ceiling[:-1]+1e-5<goal[:-1]).any():
  return (ceiling[-2],np.nan,0,'Reach ceiling','')
 Q,Y=unique(A[W[:,-1]>0][:,cols],W[W[:,-1]>0])
 m,n=Q.shape
 M=vstack([hstack([csr_matrix(np.ones((1,n))),csr_matrix((1,m))]),
          hstack([-Q,eye(m)]),hstack([csr_matrix((len(goal)-1,n)),-csr_matrix(Y[:,:-1].T)])],format='csr')
 with warnings.catch_warnings():
  warnings.filterwarnings('ignore',message='Unrecognized options detected.*')
  b=np.r_[K,np.zeros(m),-goal[:-1]+1.e-7]
  res=milp(np.r_[np.zeros(n),-Y[:,-1]],integrality=np.r_[np.ones(n),np.zeros(m)],bounds=Bounds(0.,1.),
           constraints=LinearConstraint(M,-np.inf,b),options={'time_limit':90.,'mip_rel_gap':0.,'mip_abs_gap':1.e-7,'mip_feasibility_tolerance':1e-9})
 if res.status==2:
  checks=goal.copy();checks[-1]=0
  flag=one(A,cols,W,checks,K)[0]
  return (ceiling[-2],np.nan,0,flag,'')
 assert res.success,res.message
 chosen=cols[res.x[:n]>.5]
 tally=W[A[:,chosen].getnnz(axis=1)>0].sum(0)
 assert len(chosen)<=K and (tally[:-1]+2.e-5>=goal[:-1]).all() and abs(res.fun+tally[-1])<.00005
 checks=goal.copy();checks[-1]=tally[-1]+.001
 method=one(A,cols,W,checks,K)[0]
 return (ceiling[-2],tally[-1],int(tally[-1]+2e-5>=goal[-1]),method,' '.join(map(str,chosen)))
def main():
 rows=[]
 for c,target in [('Wuhan','Local'),('Changsha','Common')]:
  df=pd.read_csv(results/(c+'_rotation.csv')).query("offset==0 and mode=='Reallocate' and target==@target")
  pivot=df.pivot(index='rep',columns='version',values='success')
  before=pd.read_csv(parent/'results'/(c+'_rural_siting.csv')).set_index(['rep','menu'])
  with np.load(parent/'data/profiles'/(c+'_rural.npz')) as z:mass=z['mass']
  A=load_npz(parent/'data/profiles'/(c+'_rural_cover.npz')).astype(float)
  for rep in pivot[pivot.Scoped.ne(pivot.Unscoped)].index:
   o=before.loc[rep,'O'];ref=items(before.loc[rep,'N'].list_code)
   candidates=items(o.list_code);base=sorted(set(range(A.shape[1]))-candidates)
   X=mass*(A[:,base].getnnz(axis=1)==0)[:,None]
   W=np.c_[X[:,:-2],X[:,-3:].sum(1)]
   rates=o.rate_required/100 if target=='Local' else .002
   goal=np.r_[W.sum(0)[:-1]*rates,o.total_required]
   a,b=[df[(df.rep==rep)&(df.version==v)].iloc[0] for v in ('Scoped','Unscoped')]
   def actual(r):return (ref-items(r.removed))|items(r.moved)
   sc,un=actual(a),actual(b)
   assert len(sc)==len(un)==len(ref)
   winners=sc if a.success else un
   losses=un if a.success else sc
   for scenario,selection in [('Scoped',sc),('Unscoped',un)]+[('Without '+str(n),winners-{n}) for n in sorted(winners-losses)]:
    rural,best,hit,check,chosen=choose(A,selection,W,goal,int(o.openings))
    if scenario in ('Scoped','Unscoped'):assert hit==int(scenario==('Scoped' if a.success else 'Unscoped'))
    print(c,rep,scenario,hit,round(best,3),round(goal[-1],3),check,flush=True)
    rows.append(dict(city=c,rep=rep,target=target,scenario=scenario,sites=len(selection),rural_union=rural,rural_goal=goal[-2],
       total_goal=goal[-1],constrained_total=best,met=hit,upper_check=check,maximizer=chosen))
 pd.DataFrame(rows).to_csv(outputs/'pivotal.csv',index=False,float_format='%.12g')
if __name__=='__main__':main()
