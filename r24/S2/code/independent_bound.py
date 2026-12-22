"""A common, independent audit of a failed request for several service thresholds.
Use 0 <= fraction <= 2 to compute an LP certificate without testing LP infeasibility.
If it is inconclusive, solve a separate direct feasibility formulation on all rows.
"""
from common import *
from scipy.sparse import vstack,hstack,eye,csr_matrix
from scipy.optimize import milp,linprog,Bounds,LinearConstraint
import warnings
class BetterPlan(ValueError):
 def __init__(self,selected,summary):
  self.selected=selected
  super().__init__(summary)
def one(A,columns,weights,demands,K,seconds=80.):
 z=A[:,sorted(columns)]
 rows=np.flatnonzero((np.diff(z.indptr)>0)&(weights[:,-1]>0))
 if not len(rows):return 'zero reach',0.
 q=z[rows];benefit=weights[rows]
 threshold=demands-1.e-7
 keep=threshold>0;threshold=threshold[keep];benefit=benefit[:,keep]
 cap=float((benefit.sum(0)/threshold).min())
 if cap<1.-1.e-8:return 'reach ceiling',cap
 # An individual column sum overcounts overlapping homes and thus bounds the true gain.
 total=q.T@benefit
 best=np.sort(total,axis=0)[-K:].sum(0)
 simple=float((best/threshold).min())
 if simple<1.-1.e-8:return 'opening bound',simple
 m,n=q.shape
 b=np.r_[K,np.zeros(m+len(threshold))]
 C=vstack([hstack([csr_matrix(np.ones((1,n))),csr_matrix((1,m))]),hstack([-q.astype(float),eye(m)]),
           hstack([csr_matrix((len(threshold),n)),-csr_matrix(benefit.T)])],format='csr')
 target=np.r_[np.zeros(1+m),threshold]
 B=hstack([C,csr_matrix(target[:,None])],format='csr')
 obj=np.r_[np.zeros(m+n),1.]
 up=np.r_[np.ones(m+n),2.]
 with warnings.catch_warnings():
  warnings.filterwarnings('ignore',message='Unrecognized options detected.*')
  relaxation=linprog(-obj,A_ub=B,b_ub=b,bounds=np.column_stack((np.zeros_like(up),up)),method='highs')
  if relaxation.success:
   a=np.maximum(0.,-relaxation.ineqlin.marginals)
   upper=float(a@b+np.maximum(0.,obj-a@B)@up)+1.e-10
   if upper<1-1.e-8:return 'LP dual',upper
  else:upper=np.nan
  options=dict(time_limit=seconds,mip_rel_gap=0.,mip_abs_gap=1.e-8,mip_feasibility_tolerance=1.e-9,primal_feasibility_tolerance=1.e-9)
  cost=np.zeros(n+m)
  for pre in (False,True):
   result=milp(cost,integrality=np.r_[np.ones(n),np.zeros(m)],bounds=Bounds(0.,1.),
               constraints=LinearConstraint(C,-np.inf,b-target),options={**options,'presolve':pre})
   if result.status==2:return 'direct integer',upper
   if result.success:
    js=np.flatnonzero(result.x[:n]>.5)
    actual=benefit[(q[:,js].getnnz(axis=1)>0)].sum(0)
    raise BetterPlan(tuple(sorted(columns)[i] for i in js),('Counterexample',len(js),K,actual-threshold))
  raise RuntimeError(result.message)
