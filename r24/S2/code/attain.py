"""Find an opening portfolio for fixed rate and total requirements.
An optional objective favours plans avoiding venues shared by earlier portfolios.
"""
from common import *
from optimizer import PTOL,TOL
from scipy.sparse import vstack,hstack,csr_matrix
from scipy.optimize import milp,Bounds,LinearConstraint
import warnings

def attainable(p,r,goal=0.,extra=False,avoid=None,missing=None,timeout=4,order=False):
    if extra and p.denom[-3]<=0:raise ValueError('Empty subgroup')
    if p.n==0:return (p.check([]),'ok') if goal<=0 and r<=0 else (None,'ceiling')
    g=p.w[:,:-2] if extra else p.w[:,:-3]
    den=p.denom[:-2] if extra else p.denom[:-3]
    candidate=p.c.candidates[p.sel]
    avoid=() if avoid is None else avoid
    use=np.ones(p.n,bool)
    if missing is not None:use &= candidate!=missing
    ok=(p.incidence@use)>0
    if p.wgt[ok].sum()+TOL<goal or np.any(g[ok].sum(0)+TOL<den*r/100):return None,'ceiling'
    C=[p.mat,hstack([csr_matrix((len(den),p.n)),csr_matrix(-g.T)])]
    rhs=np.r_[p.k,np.zeros(p.p),-den*r/100+1e-7]
    if order:
        assert not avoid and missing is None
        extra_order=p.order(extra)
        C.append(extra_order);rhs=np.r_[rhs,np.zeros(extra_order.shape[0])]
    if goal>0.:
        C.append(csr_matrix(np.r_[np.zeros(p.n),-p.wgt][None,:]));rhs=np.r_[rhs,-goal+1.e-7]
    M=vstack(C,format="csr")
    cost=np.isin(candidate,list(avoid)).astype(float)
    obj=np.r_[cost,np.zeros(p.p)]
    up=np.r_[use.astype(float),np.ones(p.p)]
    opt=dict(mip_rel_gap=0.,mip_abs_gap=1e-8,primal_feasibility_tolerance=1e-9,mip_feasibility_tolerance=1e-9,time_limit=timeout)
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='Unrecognized options detected.*')
        states=[]
        for presolve in (True,False):
            ans=milp(obj,integrality=p.integrality,bounds=Bounds(0.,up),
                  constraints=LinearConstraint(M,-np.inf,rhs),options={**opt,'presolve':presolve})
            if ans.status in (0,1) and ans.x is not None:
                js=np.flatnonzero(ans.x[:p.n]>.5)
                sol=p.check(js)
                assert use[js].all() and sol.total+TOL>=goal and sol.rate+PTOL>=r
                assert (not extra or sol.sparse+PTOL>=r)
                return sol,'ok'
            states.append(ans.status)
    if states==[2,2]:return None,'infeasible'
    return None,'unresolved'

