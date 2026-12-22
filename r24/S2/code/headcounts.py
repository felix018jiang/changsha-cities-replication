"""Complete the joint old and new absolute target test, without counting a reclassified baseline."""
from common import *
from check_portable import verify,decode,close
from upper_integer import solve
from independent_bound import one,BetterPlan
from scipy.optimize import milp,Bounds,LinearConstraint
from scipy.sparse import vstack,hstack,csr_matrix,eye
import sys,warnings,time
def decide(A,allowed,gain,request,B,avoid):
 # Direct continuous constraints and outcome replay. Any impossibility needs a separate upper bound.
 group=sorted(allowed)
 valid=(A[:,group].getnnz(axis=1)>0)&(gain[:,-1]>0)
 Q=A[valid][:,group].astype(float);h=gain[valid]
 m,n=Q.shape
 if m and n:
  cost=np.r_[np.isin(group,list(avoid)).astype(float),np.zeros(m)]
  mat=vstack([csr_matrix(np.r_[np.ones(n),np.zeros(m)][None,:]),hstack([-Q,eye(m)]),
              hstack([csr_matrix((len(request),n)),-csr_matrix(h.T)])],format='csr')
  b=np.r_[B,np.zeros(m),-request+1.e-7]
  with warnings.catch_warnings():
   warnings.filterwarnings('ignore',message='Unrecognized options detected.*')
   answer=milp(cost,integrality=np.r_[np.ones(n),np.zeros(m)],bounds=Bounds(0.,1.),constraints=LinearConstraint(mat,-np.inf,b),
       options=dict(time_limit=3.,mip_rel_gap=0.,mip_feasibility_tolerance=1.e-9,primal_feasibility_tolerance=1.e-9))
   if answer.x is not None:
    choice=tuple(np.asarray(group)[answer.x[:n]>.5])
    achieved=gain[A[:,choice].getnnz(axis=1)>0].sum(0)
    if len(choice)<=B and (achieved+1.e-6>=request).all():return choice,'direct witness'
 try:
  try:how,up=solve(A,allowed,gain,request,B,seconds=15)
  except RuntimeError:how,up=one(A,allowed,gain,request,B,seconds=90)
  return None,how
 except BetterPlan as e:return e.selected,'alternative union'
def run(city):
 old={}; t=time.monotonic()
 def earlier(i,choices,A,w,den,target,B,output,attained):
  old[i]=(target.positive_floor,np.r_[den[:-2]*target.rate_required/100,target.total_required],choices['O'])
 verify(city,'rural',callback=earlier)
 base=city+'_policy_'
 l=read(base+'losses').set_index(['rep','menu'])
 z=read(city+'_prior_headcounts').set_index(['rep','menu'])
 file=R/(base+'replies.csv')
 plans={} if not file.exists() else {key:[decode(v) for v in d.selection] for key,d in read(file.stem,dtype={'selection':str}).groupby(['rep','menu'])}
 rows=[];extra=[]
 def test(i,choices,A,w,den,target,B,output,attained):
  positive,needed,earlier_pool=old[i]
  if not target.positive_floor or not positive:return
  now=np.r_[den[:-2]*target.rate_required/100,target.total_required]
  goal=np.maximum(needed,now)
  gain=np.column_stack([w[:,:-2],w[:,-3:].sum(1)])
  assert choices['O']==earlier_pool
  for k in ['O','D','G','N','SN','SD','RN']:
   a=l.loc[i,k];prior=z.loc[i,k]
   assert prior.paired and a.positive
   selected=choices[k];common=set(selected);count=0;added=0
   def tell(initial,robust,status,missing=None):
    assert not robust or (a.robust and initial)
    assert not initial or a.initial
    rows.append(dict(city=city,rep=i,menu=k,initial=a.initial,robust=a.robust,both=initial,protected=robust,
       extra=added,usable=count,status=status,loss=missing))
   def add(take):
    nonlocal count,common
    valid=gain[A[:,list(take)].getnnz(axis=1)>0].sum(0)
    assert len(take)<=B and set(take)<=selected
    if (valid+4.e-5>=goal).all():
     count+=1;common.intersection_update(take)
     return True
    return False
   for plan in plans.get((i,k),[]):add(plan)
   assert count==prior.satisfies_old
   if not a.initial:tell(False,False,'failed new test');continue
   while True:
    if count and not common:
     tell(True,True,'all single losses');break
    if count and not a.robust:
     tell(True,False,'failed new loss test',a.missing);break
    missing=min(common) if count else None
    allowed=selected-{missing}
    plan,why=decide(A,allowed,gain,goal,B,common if count else ())
    if plan is None:
     tell(bool(count),False,why,missing)
     break
    assert missing not in plan and add(plan)
    extra.append(dict(city=city,rep=i,menu=k,step=added,absent=missing,selection=' '.join(map(str,plan)),method=why))
    added+=1
  if i%50==0:print(city,i,len(rows),len(extra),round(time.monotonic()-t,1),flush=True)
 verify(city,'rural960',callback=test)
 fields='city rep menu initial robust both protected extra usable status loss'.split()
 tab=pd.DataFrame(rows,columns=fields);assert len(tab)==z.paired.eq(True).sum()
 ext=pd.DataFrame(extra,columns='city rep menu step absent selection method'.split())
 save(tab,city+'_double_targets');save(ext,city+'_double_plans')
 sums=[]
 for k in ['G','D','N','O','SD','SN','RN']:
  d=tab[tab.menu==k]
  sums.append(dict(city=city,menu=k,paired=len(d),**{j:d[j].eq(True).sum() for j in ['initial','robust','both','protected']}))
 save(pd.DataFrame(sums),city+'_double_summary')
 print(pd.DataFrame(sums).to_string(index=False))
if __name__=='__main__':
 for c in sys.argv[1:]:run(c)
