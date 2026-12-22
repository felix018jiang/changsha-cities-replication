"""Additional openings for first presence at a fixed total, with any one listing loss."""
from common import *
from frontier import paired,solution
from optimizer import Problem,TOL,ids
from transfer_withdrawals import sites
from scipy.sparse import csr_matrix,hstack,vstack
from scipy.optimize import milp,LinearConstraint,Bounds
from time import monotonic
import warnings,sys,argparse
def plans(p,indicator,goal,missing,avoid,maximum=None):
 g=len(indicator)
 mask=p.c.candidates[p.sel]
 ng=hstack([-csr_matrix(indicator,dtype=float),csr_matrix((g,p.p))])
 tot=csr_matrix(np.r_[np.zeros(p.n),-p.wgt][None,:])
 mat=vstack([p.mat,ng,tot],format='csr')
 rhs=np.r_[p.n if maximum is None else maximum,np.zeros(p.p),-np.ones(g),-goal+1e-7]
 if maximum is None:cost=np.ones(p.n)
 else:cost=np.isin(mask,list(avoid)).astype(float)
 obj=np.r_[cost,np.zeros(p.p)];allow=np.r_[mask!=missing,np.ones(p.p,bool)]
 opt={'mip_rel_gap':0.,'mip_abs_gap':1e-8,'primal_feasibility_tolerance':1e-9,'mip_feasibility_tolerance':1e-9}
 with warnings.catch_warnings():
  warnings.filterwarnings('ignore',message='Unrecognized options detected.*')
  for presolve in (True,False):
   res=milp(obj,integrality=p.integrality,bounds=Bounds(0.,allow.astype(float)),
       constraints=LinearConstraint(mat,-np.inf,rhs),options=dict(opt,presolve=presolve,time_limit=60. if maximum is None else 1.0))
   if res.success or (maximum is not None and res.x is not None):
    indices=np.flatnonzero(res.x[:p.n]>.5)
    if maximum is None:assert abs(res.fun-len(indices))<1e-6
    else:assert len(indices)<=maximum
    r=solution(p,indices)
    assert r.total+TOL>=goal and r.rate>0 and (g==len(p.denom)-3 or r.sparse>0)
    assert missing not in sites(r.sites)
    return sites(r.sites)
   if maximum is not None:return None
 raise RuntimeError(res.message)
def calculate(city,start=1,stop=200):
 stem=city+'_presence'
 prior=read(city+'_first_gain',dtype={'plan':str,'list_code':str}).set_index(['rep','menu','promise'])
 transfer=city+'_transfer_alternatives'
 saved={}
 if (R/(transfer+'.csv')).exists():
  src=read(transfer,dtype={'sites':str})
  for k,h in src.groupby(['rep','menu']):
   saved[k]=[sites(a.sites) for a in h.itertuples()]
 t=monotonic()
 def resume(tail,kind):
  if start==1:return []
  part=read(stem+tail+'_partial',L,dtype=kind).query('rep<@start')
  return part.to_dict('records')
 result=resume('',{'weakest':str});witness=resume('_proof',{'plan':str})
 def record(where,extra):
  save(pd.DataFrame(result),stem+extra,where)
  if witness:save(pd.DataFrame(witness),stem+'_proof'+extra,where)
 for i,c,nominal,q,ref in paired(city,'rural'):
  if i<start:continue
  if i>stop:break
  B=c.B;target=.9*ref.total_at_open_max
  for name in ['O','G','D','N','SD','SN','RN']:
   p=Problem(c,name);choices=c.candidates[p.sel];lookup={j:k for k,j in enumerate(choices)}
   pool=set(choices)
   labels=set(c.candidates[c.menus[name]])
   # A site not reaching an unserved resident cannot contribute to a valid plan.
   contrib=(p.incidence.T@p.w[:,:-2]).T
   loss=p.incidence.T@(p.wgt*(np.diff(p.incidence.indptr)==1))
   loss_id=choices[loss.argmax()] if len(loss) else None
   ceiling=p.total-max(loss,default=0.)
   for tag in (['rural','district'] if name in ('O','G','D','N') else ['rural']):
    extra=tag=='rural'
    original=prior.loc[(i,name,tag)]
    assert sites(original.list_code)==labels and abs(target-original.target)<TOL
    incidence=(contrib if extra else contrib[:-1])>0.
    count=incidence.sum(1)
    assert count.min()==original.min_options
    key=dict(city=city,rep=i,promise=tag,menu=name)
    source=len(witness)
    def finish(reason,bind=None,minimum=None):
     result.append(dict(**key,review=len(labels),cap=B,target=target,min_options=count.min(),
       weakest=ids(np.flatnonzero(count==count.min())),no_option=(count==0).sum(),one_option=(count==1).sum(),
       smallest_total=ceiling,initial_min=original.joint_n,original=original.state,
       initial=original.state=='included',state=reason,critical=bind,required=minimum,robust=minimum is not None and minimum<=B,
       more=None if minimum is None else minimum-B,evidence=len(witness)-source))
    if count.min()==0:finish('missing group');continue
    if count.min()==1:
     finish('sole option',int(choices[incidence[count.argmin()].argmax()]));continue
    if p.total+TOL<target:finish('total unreachable');continue
    if ceiling+TOL<target:finish('total after loss',int(loss_id));continue
    assert pd.notna(original.joint_n)
    lower=max(B,int(original.joint_n));common=pool.copy();bind=None
    def offer(plan):
     nonlocal common
     if not plan or len(plan)>lower or not plan<=pool or not common-plan:return False
     q=solution(p,[lookup[k] for k in plan])
     if q.total+TOL<target or q.rate<=0 or (extra and q.sparse<=0):return False
     witness.append(dict(**key,step=len(witness)-source,plan=ids(plan),total=q.total,district=q.rate,rural=q.sparse))
     common&=plan
     return True
    assert offer(sites(original.plan))
    for item in saved.get((i,name),[]):offer(item)
    priority=dict(zip(choices,loss+target*(incidence/count[:,None]).max(0)))
    while common:
     absent=max(common,key=lambda j:(priority[j],-j))
     test=plans(p,incidence,target,absent,common,lower)
     if test is None:
      test=plans(p,incidence,target,absent,common)
      if len(test)>lower:
       lower=len(test);bind=absent
     assert offer(test)
    finish('survives' if lower==B else 'needs openings',bind,lower)
  if i%10==0:
   print(city,i,len(witness),round(monotonic()-t,1),flush=True)
   record(L,'_partial')
 if stop<200:return
 record(R,'')
 z=pd.DataFrame(result);assert len(z)==2200 and not z.duplicated(['rep','menu','promise']).any()
 assert (z.initial|~z.robust).all()
 for (k,g),f in z.groupby(['promise','rep']):
  unrestricted=f[f.menu=='O'].iloc[0]
  if not unrestricted.robust:assert not f.robust.any()
  if pd.isna(unrestricted.required):assert f.required.isna().all()
  else:assert f.required.dropna().ge(unrestricted.required).all()
 stats=z.groupby(['city','promise','menu']).agg(first=('initial','sum'),robust=('robust','sum'),any_budget=('required','count'),
                extra_if_finite=('more','median'),minimum_options=('min_options','median')).reset_index()
 print(stats.to_string(index=False));save(stats,stem+'_summary')
if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('city');parser.add_argument('--start',type=int,default=1)
 parser.add_argument('--stop',type=int,default=200);args=parser.parse_args()
 calculate(args.city,args.start,args.stop)

