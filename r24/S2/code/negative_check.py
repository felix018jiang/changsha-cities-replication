"""An independent bound for every withdrawn-site total failure, using unmerged profiles."""
from common import *
import warnings
from scipy.optimize import linprog,milp,Bounds,LinearConstraint
from scipy.sparse import hstack,vstack,eye,csr_matrix
def certify(matrix,mask,p,g,rden,district,rate,target,subset,eligible,achieved):
 # Use individual origin profiles as in the input files. No common
 # site-pattern reduction, no assignment or solution from the study solver.
 ix=sorted(eligible)
 loc=matrix[mask][:,ix].astype(float)
 pos=np.flatnonzero(np.diff(loc.indptr))
 use=np.flatnonzero(mask)[pos]
 w=p[use]
 incidence=loc[pos]
 n=len(ix);m=len(use)
 districts=np.stack([w*(g[use]==k) for k in range(7)])
 base=district.copy()
 if subset is not None:
  districts=np.vstack([districts,subset[use]])
  base=np.r_[base,rden]
 A=vstack([hstack([-incidence,eye(m)]),csr_matrix(np.r_[np.ones(n),np.zeros(m)][None,:]),
            hstack([csr_matrix((len(base),n)),-csr_matrix(districts)])],format='csr')
 b=np.r_[np.zeros(m),46,-rate*base/100+1e-7]
 prize=np.r_[np.zeros(n),w]
 lp=linprog(-prize,A_ub=A,b_ub=b,bounds=(0.,1.),method='highs')
 assert lp.success
 u=np.maximum(0,-lp.ineqlin.marginals)
 upper=float(u@b+np.maximum(0.,prize-u@A).sum())+1e-6
 assert achieved-3.e-5<=upper and upper+1.e-6>=-lp.fun,(upper,achieved)
 if upper+2.e-5<target:
  return dict(check='LP upper bound',lp_bound=upper,upper=upper,margin=target-upper)
 with warnings.catch_warnings():
  warnings.filterwarnings('ignore',message='Unrecognized options detected.*')
  opts={'presolve':False,'mip_rel_gap':0.,'mip_abs_gap':1e-8,'mip_feasibility_tolerance':1e-9}
  check=milp(-prize,integrality=np.r_[np.ones(n),np.zeros(m)],bounds=Bounds(0,1),constraints=LinearConstraint(A,-np.inf,b),options=opts)
 assert check.success
 cap=-check.mip_dual_bound
 assert cap+2.e-5<target and abs(-check.fun-achieved)<3.e-5,(cap,target,-check.fun,achieved)
 return dict(check='Uncompressed MILP',lp_bound=upper,upper=cap,margin=target-cap)
