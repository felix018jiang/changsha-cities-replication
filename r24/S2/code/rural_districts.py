"""How many districts can share rural gains in a single feasible selection?"""
from common import *
from district_profiles import iterate
from scipy.sparse import csr_matrix,eye,vstack,hstack
from scipy.optimize import Bounds,milp,LinearConstraint
from time import monotonic
import sys,warnings
def unique(inc,mass):
 # Only the columns still available can change a decision.
 lookup={};choices=[]
 where=np.diff(inc.indptr)>0
 cohorts=inc[where];values=mass[where]
 index=[]
 for u,v in zip(cohorts.indptr[:-1],cohorts.indptr[1:]):
  sig=tuple(cohorts.indices[u:v])
  index.append(lookup.setdefault(sig,len(lookup)))
 compressed=np.zeros((len(lookup),mass.shape[1]))
 if len(index):np.add.at(compressed,index,values)
 matrix=csr_matrix((np.ones(sum(len(k) for k in lookup)),np.fromiter((j for k in lookup for j in k),dtype=int),
  np.r_[0,np.cumsum([len(k) for k in lookup])].astype(int)),shape=(len(lookup),inc.shape[1]))
 return matrix,compressed
def optimise(A,allow,X,U,K,T,r,mode):
 place=np.asarray(allow,int);M=A[:,place]
 goal=[X];d=[X.sum(0)*r/100.]
 if mode!='zero':
  goal.append(U.sum(1,keepdims=True));d.append(np.r_[U.sum()*r/100])
 if mode=='floor':
  nonempty=U.sum(0)>0
  goal.append(U[:,nonempty]);d.append(U[:,nonempty].sum(0)*r/100.)
 goal.append(X.sum(1,keepdims=True));d.append(np.r_[T])
 W=np.column_stack(goal);req=np.concatenate(d)
 A0=M.T@U>0
 active=(M.T@X.sum(1))>0
 if mode=='zero':active&=~A0.any(1)
 loc=place[active];touched=A0[active];n=len(loc)
 if n==0:return None
 rows=X.sum(1)>0
 l,V0=unique(A[rows][:,loc],W[rows]);m=len(V0)
 if (V0.sum(0)+1.e-7<req).any():return None
 C=vstack([hstack([csr_matrix(np.ones((1,n))),csr_matrix((1,m))]),hstack([-l,eye(m)]),
   hstack([csr_matrix((len(req),n)),-csr_matrix(V0.T)])],format='csr')
 rhs=np.r_[K,np.zeros(m),-req+1.e-7]
 use=mode in ('least','most')
 ng=touched.shape[1] if use else 0
 integer=np.r_[np.ones(n),np.zeros(m),np.ones(ng)]
 obj=np.r_[np.zeros(n+m),np.ones(ng)*(1. if mode=='least' else -1.)]
 if use:
  # Each district with a new rural beneficiary counts once, including those
  # reached over a boundary. Denying credit cannot hide a gain.
  a,b=np.nonzero(touched)
  line=np.arange(len(a))
  implications=csr_matrix((np.r_[np.ones(len(a)),-np.ones(len(a))],
       (np.r_[line,line],np.r_[a,n+m+b])),shape=(len(a),n+m+ng))
  converse=hstack([-csr_matrix(touched.T.astype(float)),csr_matrix((ng,m)),eye(ng)])
  C=vstack([hstack([C,csr_matrix((len(rhs),ng))]),implications,converse],format='csr')
  rhs=np.r_[rhs,np.zeros(len(a)+ng)]
 with warnings.catch_warnings():
  warnings.filterwarnings('ignore',message='Unrecognized options detected.*')
  for pre,secs in [(True,30.),(False,180.)]:
   sol=milp(obj,integrality=integer,bounds=Bounds(0,1),constraints=LinearConstraint(C,-np.inf,rhs),options=dict(
    mip_rel_gap=0.,mip_abs_gap=1.e-8,mip_feasibility_tolerance=1.e-9,primal_feasibility_tolerance=1.e-9,time_limit=secs,presolve=pre))
   if sol.status==2:return None
   if not sol.success:continue
   chosen=loc[sol.x[:n]>.5];selected=A[:,chosen].getnnz(axis=1)>0
   got=W[selected].sum(0)
   if len(chosen)>K or (got<req-2.e-5).any():continue
   actual=U[selected].sum(0)
   hit=np.flatnonzero(actual>0)
   if use:assert len(hit)==round(abs(sol.fun)) and abs(sol.fun-sol.mip_dual_bound)<1.e-6
   if mode=='zero':assert not len(hit)
   return dict(selected=' '.join(map(str,chosen)),total=got[-1],rural=actual.sum(),served=len(hit),
     beneficiaries=' '.join('D%02d'%(j+1) for j in hit))
  raise RuntimeError(sol.message)

def run(city):
 before=monotonic();out=[];plans=[]
 def process(c,h,i,k,A,allow,X,U,K,T,r,two,three):
  key=dict(city=c,metres=h,rep=i,menu=k);demand=U.sum(0)
  all_rural=U[A[:,allow].getnnz(axis=1)>0].sum(0)
  district=demand>0
  x=dict(**key,district_test=two,aggregate_test=three,
    groups=district.sum(),potential=(all_rural>0).sum(),attain_rate=((all_rural+1.e-7>=demand*r/100)&district).sum(),
    substantial=(demand>=1000).sum(),substantial_possible=((demand>=1000)&(all_rural>0)).sum(),
    zero=None,each=None,least=None,most=None)
  def estimate(test):
   result=optimise(A,allow,X,U,K,T,r,test)
   if result is not None:plans.append(dict(**key,test=test,**result))
   return result
  if two:x['zero']=estimate('zero') is not None
  if three:
   x['least']=estimate('least')['served'];x['most']=estimate('most')['served']
   x['each']=estimate('floor') is not None if x['groups']==x['attain_rate'] else False
   assert 1<=x['least']<=x['most']<=x['potential']<=x['groups']
   if x['each']:assert x['most']==x['groups']
  out.append(x)
  if len(out)%40==0:
   print(c,h,i,len(out),len(plans),round(monotonic()-before,2),flush=True)
   save(pd.DataFrame(out),city+'_internal_cases',L)
 cases=['city','metres','rep','menu','district_test','aggregate_test','groups','potential','attain_rate','substantial','substantial_possible','zero','each','least','most']
 details=['city','metres','rep','menu','test','selected','total','rural','served','beneficiaries']
 iterate(city,process)
 save(pd.DataFrame(out,columns=cases),city+'_internal_cases')
 save(pd.DataFrame(plans,columns=details),city+'_internal_plans')
 print('Complete',city,len(out),len(plans),round(monotonic()-before,2))
if __name__=='__main__':
 for city in sys.argv[1:] or ['Circles',*META]:run(city)
