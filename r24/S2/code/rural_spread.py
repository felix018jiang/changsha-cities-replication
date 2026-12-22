"""Total newly covered at different requirements for the spread of rural gains."""
from common import *
from district_profiles import iterate
from rural_districts import unique
from scipy.sparse import vstack,hstack,csr_matrix,eye
from scipy.optimize import milp,Bounds,LinearConstraint
from time import monotonic
import warnings,sys

def solve(A,allow,X,U,B,T,r,k):
 # k=0 restricts gains for rural residents to one home district.
 groups=U.sum(0)>0
 places=np.array(allow,int)
 by=X.sum(1);use=(A[:,places].T@by)>0;places=places[use]
 W=np.c_[X,U.sum(1),by]
 sel=by>0
 q,Y=unique(A[sel][:,places],W[sel])
 m,n=q.shape
 v=A[:,places].T@U[:,groups]>0
 d=v.shape[1];assert d==6
 need=np.r_[W.sum(0)[:-1]*r/100.,T]
 rhs=np.r_[B,np.zeros(m),-need+1.e-7]
 cap=hstack([csr_matrix(np.ones((1,n))),csr_matrix((1,m+d))])
 attach=hstack([-q,eye(m),csr_matrix((m,d))])
 floors=hstack([csr_matrix((len(need),n)),-csr_matrix(Y.T),csr_matrix((len(need),d))])
 if k:
  B1=hstack([-csr_matrix(v.T.astype(float)),csr_matrix((d,m)),eye(d)])
  B2=csr_matrix(np.r_[np.zeros(m+n),-np.ones(d)][None,:])
  rhs=np.r_[rhs,np.zeros(d),-k]
 else:
  # A selected site marks every rural group it would reach in the active population.
  a,b=np.nonzero(v)
  B1=csr_matrix((np.r_[np.ones(len(a)),-np.ones(len(a))],
    (np.tile(np.arange(len(a)),2),np.r_[a,n+m+b])),shape=(len(a),n+m+d))
  B2=csr_matrix(np.r_[np.zeros(m+n),np.ones(d)][None,:])
  rhs=np.r_[rhs,np.zeros(len(a)),1.]
 C=vstack([cap,attach,floors,B1,B2],format='csr')
 obj=np.r_[np.zeros(n),-Y[:,-1],np.zeros(d)]
 integer=np.r_[np.ones(n),np.zeros(m),np.ones(d)]
 with warnings.catch_warnings():
  warnings.filterwarnings('ignore',message='Unrecognized options detected.*')
  for pre in (True,False):
   ans=milp(obj,integrality=integer,bounds=Bounds(0,1),constraints=LinearConstraint(C,-np.inf,rhs),
     options=dict(mip_rel_gap=0.,mip_abs_gap=1.e-8,time_limit=90.,presolve=pre,
                 mip_feasibility_tolerance=1.e-9,primal_feasibility_tolerance=1.e-9))
   if not ans.success:continue
   js=places[ans.x[:n]>.5];on=A[:,js].getnnz(axis=1)>0
   actual=W[on].sum(0)
   spread=U[on].sum(0)
   ng=int((spread>0).sum())
   assert ng>=k if k else ng==1
   assert (actual+2.e-5>=need).all() and len(js)<=B
   assert abs(ans.fun+actual[-1])<2.e-5 and abs(ans.mip_dual_bound+actual[-1])<3.e-5
   return js,actual[-1],actual[-2],spread,ng,actual[:-2],-ans.mip_dual_bound
 raise RuntimeError((k,ans.message))

def run():
 base=read('Circles_internal_cases').query("menu=='O' and aggregate_test").set_index('rep')
 rows=[];areas=[];t0=monotonic()
 districts=read('targets',OLD/'data').district.tolist()
 def work(city,h,i,name,A,allow,X,U,K,T,r,two,three):
  if name!='O' or not three:return
  q=base.loc[i]
  assert q.groups==q.substantial==6 and K==46
  tests=list(range(1,int(q.most)+1))
  if q.least==1:tests.append(0)
  ref=None;last=None
  for k in tests:
   js,total,rural,gains,breadth,limits,bound=solve(A,allow,X,U,K,T,r,k)
   if ref is None:ref=total
   if k and last is not None:assert total<=last+2.e-5
   last=total
   assert total<=ref+2.e-5
   record=dict(rep=i,k=k)
   rows.append(dict(**record,claim=r,benchmark=T,rural_target=r*U.sum()/100,all_eligible=X.sum(),
     selection=' '.join(map(str,js)),sites=len(js),n=breadth,total=total,upper=bound,
     difference=ref-total,share=100*(ref-total)/ref,rural=rural))
   for j,loc in enumerate(districts):
    rural0=U[:,j].sum();ordinary=X[:,j].sum()
    areas.append(dict(**record,district=loc,priority=ordinary,rural=rural0,served=limits[j],served_rural=gains[j],
      rate=100*limits[j]/ordinary,rural_rate=100*gains[j]/rural0 if rural0>0 else None))
  if len(rows)%12<4:print(i,len(rows),round(monotonic()-t0,2))
 iterate('Circles',work)
 a=pd.DataFrame(rows)
 assert a.rep.nunique()==len(base)==125
 save(a,'spread_optima')
 save(pd.DataFrame(areas),'spread_districts')
 print(a.groupby('k').agg({'rep':'size','difference':['min','median','max'],'sites':['min','max']}))
if __name__=='__main__':run()
