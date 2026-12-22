"""How much of the minimum rural gain can be delivered on the shorter walks?
Maximise short walks subject to the original longer-walk general and rural obligations.
"""
from common import *
from scipy.sparse import load_npz,vstack,hstack,csr_matrix,eye
from scipy.optimize import milp,Bounds,LinearConstraint
from independent_bound import one,BetterPlan
from upper_integer import solve
from collections import defaultdict
import argparse,sys,time,warnings
menus=['O','N','SD']
def unpack(s):return tuple(map(int,str(s).split()))
def matmodel(city,test='matched_walks'):
 folder=V/'profiles' if (V/'profiles').is_dir() else D/'profiles'
 stem=folder/(city+'_'+test)
 w=np.load(str(stem)+'.npz')['mass']
 far=load_npz(str(stem)+'_far.npz').astype(np.int32)
 near=load_npz(str(stem)+'_near.npz').astype(np.int32)
 assert near.shape==far.shape
 assert ((far-near).data>=0).all()
 A=vstack([far,near],format='csr')
 outcome=np.zeros((A.shape[0],w.shape[1]))
 outcome[:len(w),:-2]=w[:,:-2]
 outcome[:len(w),-2]=w[:,-3:].sum(1)
 outcome[len(w):,-1]=w[:,-3]
 return A,outcome,w,far
def optimize(A,allowed,credit,goals,budget,limit):
 # A simple full-precision 0-1 model after restricting to the current list.
 idx=sorted(allowed)
 z=A[:,idx].tocsr();z.sort_indices()
 grouped=defaultdict(lambda:np.zeros(credit.shape[1]))
 for r in np.flatnonzero((np.diff(z.indptr)>0)&(credit.sum(1)>0)):
  grouped[tuple(z.indices[z.indptr[r]:z.indptr[r+1]])]+=credit[r]
 live=sorted(set().union(*grouped));col={q:j for j,q in enumerate(live)}
 m=len(live)
 assert m>0
 links=[s for s in grouped if len(s)>1]
 n=len(links);coord=[(r,col[j]) for r,s in enumerate(links) for j in s]
 inc=csr_matrix((np.ones(len(coord)),([a for a,b in coord],[b for a,b in coord])),shape=(n,m))
 values=np.zeros((m+n,len(goals)+1))
 for ii,j in enumerate(live):values[ii]=grouped.get((j,),0)
 for r,s in enumerate(links):values[r+m]=grouped[s]
 upper=csr_matrix(np.r_[np.ones(m),np.zeros(n)][None,:])
 M=vstack([upper,hstack([-inc,eye(n)]),csr_matrix(-values[:,:-1].T)],format='csr')
 b=np.r_[budget,np.zeros(n),-goals+1.e-7]
 # A secondary preference for high total volume is unnecessary for this upper bound.
 params=dict(mip_rel_gap=0.,mip_abs_gap=1.e-8,time_limit=limit,mip_feasibility_tolerance=1.e-9,primal_feasibility_tolerance=1.e-9)
 with warnings.catch_warnings():
  warnings.filterwarnings('ignore',message='Unrecognized options detected.*')
  for toggle in (True,False):
   res=milp(-values[:,-1],integrality=np.r_[np.ones(m),np.zeros(n)],bounds=Bounds(0,1),
      constraints=LinearConstraint(M,-np.inf,b),options={**params,'presolve':toggle})
   if res.x is None:continue
   plan=tuple(idx[live[i]] for i in np.flatnonzero(res.x[:m]>.5))
   v=credit[A[:,plan].getnnz(axis=1)>0].sum(0)
   if len(plan)<=budget and (v[:-1]+2.e-6>=goals).all():return plan
 raise RuntimeError((res.message,res.status))
def prove(A,allowed,w,required,budget,slack=1.e-4,timeout=12.):
 # A zero-threshold final field keeps near-only rows in the independent LP test.
 demands=np.r_[required,0.]
 benefit=np.column_stack([w,w.sum(axis=1)])
 try:return solve(A,allowed,benefit,demands,budget,seconds=timeout)[0]
 except RuntimeError:return one(A,allowed,benefit,demands,budget,seconds=max(80,timeout))[0]
def run(city,start,end,connections=False):
 menus_due=['O'] if connections else menus
 p=city+'_policy_losses'
 result=read(p,dtype={'list_code':str}).set_index(['rep','menu'])
 stem=city+('_connector_burden' if connections else '_walk_burden')
 A,values,w,far=matmodel(city,'ends100' if connections else 'matched_walks')
 cases=[]
 if start>1:cases=read(stem+'_partial',L,dtype={'selection':str}).query('rep<@start').to_dict('records')
 t=time.monotonic()
 for i in range(start,end+1):
  full=result.loc[i,'O']
  available=set(unpack(full.list_code));base=np.ones(A.shape[1],int);base[list(available)]=0
  live=(far@base)==0
  gain=values*np.tile(live,2)[:,None]
  required=w[live,:-2].sum(0)*full.rate/100
  goals=np.r_[required,full.target];B=full.openings
  for k in menus_due:
   row=result.loc[i,k]
   if not row.positive or not row.initial:continue
   allowed=set(unpack(row.list_code))
   assert allowed<=available
   plan=optimize(A,allowed,gain,goals,B,35.)
   for update in range(8):
    v=gain[A[:,plan].getnnz(axis=1)>0].sum(0)
    assert (v[:-1]+2.e-6>=goals).all() and set(plan)<=allowed and len(plan)<=B
    try:
     certificate=prove(A,allowed,gain,np.r_[goals,v[-1]+1.e-4],B)
     break
    except BetterPlan as ex:plan=ex.selected
   else:raise RuntimeError((i,k,'unverified upper bound'))
   want=required[-1]
   assert abs(want-v[-1])>.00011,(i,k,want,v[-1])
   cases.append(dict(city=city,rep=i,menu=k,after_loss=row.robust,total_target=full.target,rate=full.rate,
      rural_target=want,near_max=v[-1],long_reached=v[-3],total_reached=v[-2],near_suffices=v[-1]>=want,
      min_excess=max(0.,want-v[-1]-1.e-4),min_share_pct=max(0.,100*(1.-(v[-1]+1.e-4)/want)),
      upper_method=certificate,iterations=update+1,selection=' '.join(map(str,sorted(plan)))))
  if i%10==0 or i==end:
   if cases:save(pd.DataFrame(cases),stem+'_partial',L)
   print(city,i,len(cases),round(time.monotonic()-t,3),flush=True)
 if end==200:
  fields='city rep menu after_loss total_target rate rural_target near_max long_reached total_reached near_suffices min_excess min_share_pct upper_method iterations selection'.split()
  z=pd.DataFrame(cases,columns=fields)
  assert len(z)==sum(result.xs(k,level='menu').initial.eq(True).sum() for k in menus_due)
  save(z,stem)
  if len(z):print(z.groupby('menu').agg({'rep':'size','near_suffices':'sum','min_share_pct':'median'}))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('city')
 p.add_argument('--start',type=int,default=1);p.add_argument('--end',type=int,default=200)
 p.add_argument('--connections',action='store_true')
 args=p.parse_args();run(args.city,args.start,args.end,args.connections)
