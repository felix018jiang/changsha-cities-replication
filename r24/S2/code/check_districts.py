"""Independently check extrema and zero or universal gains with reconstructed decisions."""
from common import *
from district_profiles import iterate,layer
from check_portable import decode,close
from independent_bound import one
from scipy.sparse import vstack,hstack,csr_matrix,eye
from scipy.optimize import milp,Bounds,LinearConstraint,linprog
from time import monotonic
from collections import defaultdict
import sys,warnings,math

def certify_card(A,X,U,T,r,B,lower,count):
 # Lower asks whether <= count-1 districts could receive gains.
 # Otherwise ask whether >= count+1 could receive gains.
 step=count-1 if lower else count+1
 who=(A.T@U)>0
 if not lower and who.any(0).sum()<step:return 'district bound'
 if lower:
  if step<=0:return 'positive rural target'
  possible=U[A.getnnz(axis=1)>0].sum(0)
  if np.sort(possible)[-step:].sum()<U.sum()*r/100-1.e-6:return 'rural ceiling'
 # Unmerged rows in the LP dual. The group flags respond directly to offers
 # conferring positive gains. A direct integer alternative uses all such rows.
 use=(A.T@X.sum(1))>0
 a=A[:,use].astype(float)
 live=(a.getnnz(axis=1)>0)&(X.sum(1)>0)
 mat=a[live]
 terms=np.c_[X[live],U[live].sum(1),X[live].sum(1)]
 needs=np.r_[X.sum(0)*r/100,U.sum()*r/100,T]-1.e-7
 who=who[use];m,n=mat.shape;g=who.shape[1]
 rule=np.ones(g) if lower else -np.ones(g)
 # The flag in this one-sided formulation needs just one inequality direction.
 if lower:
  i,j=np.nonzero(who)
  extra=csr_matrix((np.r_[np.ones(len(i)),-np.ones(len(i))],
        (np.tile(np.arange(len(i)),2),np.r_[i,n+m+j])),shape=(len(i),n+m+g))
 else:
  extra=hstack([-csr_matrix(who.astype(float).T),csr_matrix((g,m)),eye(g)])
 C=vstack([hstack([csr_matrix(np.ones((1,n))),csr_matrix((1,m+g))]),
    hstack([-mat,eye(m),csr_matrix((m,g))]),
    hstack([csr_matrix((len(needs),n)),-csr_matrix(terms.T),csr_matrix((len(needs),g))]),extra],format='csr')
 rhs=np.r_[B,np.zeros(m),-needs,np.zeros(extra.shape[0])]
 vec=np.r_[np.zeros(n+m),rule]
 bound=step if lower else -step
 lp=linprog(vec,A_ub=C,b_ub=rhs,bounds=(0.,1.),method='highs')
 if lp.success:
  y=np.minimum(0.,lp.ineqlin.marginals)
  dual=rhs@y+np.minimum(vec-y@C,0.).sum()
  if dual>bound+1.e-6:return 'dual bound'
 # Round every credit up and every target down for a permissive integer check.
 
 from ortools.sat.python import cp_model
 factor=10**7;mat.sort_indices()
 offers=defaultdict(lambda:np.zeros(len(needs),dtype='i8'))
 for q in range(m):
  ids=tuple(mat.indices[mat.indptr[q]:mat.indptr[q+1]])
  offers[ids]+=np.ceil(terms[q]*factor).astype('i8')+(terms[q]>0)
 model=cp_model.CpModel()
 selected=[model.new_bool_var('') for _ in range(n)]
 model.add(sum(selected)<=int(B))
 indicators=[]
 for j in range(g):
  data=[selected[k] for k in np.flatnonzero(who[:,j])]
  if not data:continue
  flag=model.new_bool_var('');model.add_max_equality(flag,data);indicators.append(flag)
 if lower:model.add(sum(indicators)<=int(step))
 else:model.add(sum(indicators)>=int(step))
 req=[[] for j in needs]
 for group,v in offers.items():
  k=selected[group[0]]
  if len(group)>1:
   k=model.new_bool_var('')
   model.add_bool_or([selected[j] for j in group]).only_enforce_if(k)
  for j in np.flatnonzero(v):req[j].append(k*int(v[j]))
 for v,t in zip(req,needs):model.add(sum(v)>=math.floor(t*factor))
 solver=cp_model.CpSolver()
 solver.parameters.num_workers=2;solver.parameters.max_time_in_seconds=2.
 if solver.solve(model)==cp_model.INFEASIBLE:return 'rounded integer bound'
 forbid=vstack([C,csr_matrix(vec[None,:])],format='csr')
 binary=np.r_[np.ones(n),np.zeros(m),np.ones(g)]
 with warnings.catch_warnings():
  warnings.filterwarnings('ignore',message='Unrecognized options detected.*')
  ans=milp(np.zeros_like(vec),integrality=binary,bounds=Bounds(0,1),
    constraints=LinearConstraint(forbid,-np.inf,np.r_[rhs,bound]),options=dict(
     presolve=False,time_limit=240,mip_feasibility_tolerance=1.e-9,mip_abs_gap=1.e-8,mip_rel_gap=0.))
 if ans.status==2:return 'direct exclusion'
 raise RuntimeError((lower,count,ans.message))
def compare(city):
 a=read(city+'_internal_reach')
 for h,tag in [(720,'rural'),(960,'rural960')]:
  x,A=layer(city,tag);n=x.shape[1]
  f=a[a.metres==h].sort_values('district')
  assert len(f)==n
  z=(A@np.ones(A.shape[1]))>0
  for j,k in enumerate(['rural','other','centre']):
   np.testing.assert_allclose(f[k],x[:,:,j].sum(0),atol=2e-5,rtol=1.e-10)
   np.testing.assert_allclose(f['reached_'+k],x[z,:,j].sum(0),atol=2e-5,rtol=1.e-10)
  v=read(city+'_internal_balance').query('metres==@h').iloc[0]
  ok=f[(f.rural>0)&(f.centre>0)]
  assert len(ok)==v.both
  total=sum(min(y.rural,y.centre) for y in ok.itertuples())
  for group in ('rural','centre'):
   pc=sum(min(y.rural,y.centre)*getattr(y,'reached_'+group)/getattr(y,group) for y in ok.itertuples())
   close(float(v[group+'_rate']),pc*100/total if total>0 else np.nan)
  d=100*(ok.reached_centre/ok.centre-ok.reached_rural/ok.rural)
  assert (d>1.e-7).sum()==v.centre and (d< -1.e-7).sum()==v.rural
def run(city):
 if city!='Circles':compare(city)
 previous=read('smod_joint').set_index(['rep','menu'])
 checks=read(city+'_internal_cases').set_index(['metres','rep','menu'])
 plans=read(city+'_internal_plans',dtype={'selected':str}).set_index(['metres','rep','menu','test'])
 assert checks.index.is_unique and plans.index.is_unique
 proofs=[];seen=set();portfolios=set()
 tic=monotonic()
 def action(c,h,i,k,A,allow,X,U,K,T,r,two,three):
  loc=h,i,k
  seen.add(loc);row=checks.loc[loc]
  assert row.district_test==two and row.aggregate_test==three
  each=U.sum(0);need=each>0
  x=A[:,allow]
  cap=U[(x@np.ones(x.shape[1]))>0].sum(0)
  assert need.sum()==row.groups and (cap>0).sum()==row.potential
  assert (each>=1000).sum()==row.substantial and ((each>=1000)&(cap>0)).sum()==row.substantial_possible
  assert ((cap>=each*r/100-1.e-7)&need).sum()==row.attain_rate
  def witness(test):
   j=(*loc,test);portfolios.add(j);p=plans.loc[j]
   names=decode(p.selected)
   assert 0<len(names)<=K and set(names)<=set(allow)
   v=np.zeros(A.shape[1],int);v[list(names)]=1
   chosen=A@v>0
   scores=X[chosen].sum(0);gains=U[chosen].sum(0)
   close(scores.sum(),p.total);close(gains.sum(),p.rural)
   assert p.total>=T-3.e-5 and (scores>=X.sum(0)*r/100-3.e-5).all()
   if test=='zero':assert not np.any(gains)
   else:assert gains.sum()>=each.sum()*r/100-3.e-5
   if test=='floor':assert (gains>=each*r/100-3.e-5).all()
   if test in ('least','most'):assert row[test]==(gains>0).sum()
   assert (gains>0).sum()==p.served
   if p.served:assert p.beneficiaries==' '.join('D%02d'%(j+1) for j in np.flatnonzero(gains>0))
  a=b=z=f=None
  if two:
   if city=='Circles':
    scr='open' if k=='O' else 'nominated'
    assert (previous.loc[(i,scr),'minimum']<=1.e-6)==row.zero
   if row.zero:witness('zero');z='witness'
   else:
    deny=np.flatnonzero((A.T@U.sum(1))>0)
    z,_=one(A,set(allow)-set(deny),np.c_[X,X.sum(1)],np.r_[X.sum(0)*r/100,T],K)
  if three:
   witness('least');witness('most')
   a=certify_card(x,X,U,T,r,K,True,int(row.least))
   b=certify_card(x,X,U,T,r,K,False,int(row.most))
   if row.each:witness('floor');f='witness'
   else:
    f,_=one(A,set(allow),np.c_[X,U[:,need],U.sum(1),X.sum(1)],np.r_[X.sum(0)*r/100,each[need]*r/100,each.sum()*r/100,T],K)
  proofs.append([h,i,k,z,a,b,f])
  if len(proofs)%25==0:print(city,len(proofs),len(portfolios),round(monotonic()-tic,1))
 iterate(city,action)
 assert set(checks.index)==seen and set(plans.index)==portfolios
 y=pd.DataFrame(proofs,columns=['metres','rep','menu','zero','least','most','each'])
 save(y,city+'_internal_checks')
 print('Verified',city,len(seen),len(portfolios),round(monotonic()-tic,1))
if __name__=='__main__':
 for city in sys.argv[1:] or ['Circles',*META]:run(city)
