"""Can fixed promises survive one refusal, with an adaptive opening decision?
All addresses, all R22 lists and all 200 splits. Uses no probability of refusal.
"""
from common import *
import sys,time
sys.path.insert(0,str(OLD/'code'))
from design import data,context,splits,BUDGET,TOL
from extensions import menus,groups,meet
def ids(s):return set(int(i) for i in str(s).split()) if not pd.isna(s) else set()
def encode(v):return ' '.join(map(str,sorted(v)))
def run():
 st=time.monotonic();facts=[];proofs=[]
 x=data()
 panels=read('joint_benchmarks',OLD/'results').query("series=='filled'").set_index('rep')
 rural=read('smod_joint').set_index(['rep','menu'])
 w=read('smod_weights',D).rural.to_numpy()
 for i,held in splits():
  if not i:continue
  c=context(x,held);classes=menus(c,c.cap)
  cols=np.flatnonzero(held)
  a=panels.loc[i]
  T,r=a.required_total,a.required_rate
  h,den=groups(c)
  use=(x.foot.getnnz(axis=1)>0)&(c.z>0)
  for name in ['grouped','addresses','nominated','open']:
   allowed=classes[name]
   act=set(cols[allowed])
   for tag in ['two','rural']:
    tr=tag=='rural'
    if tr:
     d=rural.loc[(i,name)]
     active=d.extra_possible
     first=d.maximum_sites
     weights=np.vstack([h,w[use]])
     base=np.r_[den,w[c.z>0].sum()]
    else:
     active=a[name+'_joint']
     first=a[name+'_site_columns']
     weights=h
     base=den
    key=dict(rep=i,menu=name,promise=tag)
    common=dict(**key,positive=r>1.e-7,conflict=a.higher_B_total_lower_floor,rate=r,target=T,n_list=len(act),feasible=active)
    if not active:
     facts.append(dict(**common,robust=False,state='initial failure',indispensable=None,indispensable_ids=''))
     continue
    need=ids(first)
    assert need and need<=act and len(need)<=BUDGET
    trial=0
    impossible=set()
    floors=list(zip(weights,r*base/100))+[(c.w,T)]
    def log(mode,absent,state,value,rate,solution):
     nonlocal trial
     proofs.append(dict(**key,step=trial,method=mode,excluded=absent,status=state,attained_total=value,rate_min=rate,opened=solution))
     trial+=1
    def checked(code):
     js=ids(code)
     assert js<=act and len(js)<=BUDGET
     hit=c.model.reach(np.flatnonzero(np.isin(cols,list(js))))
     total=c.w[hit].sum();rate=(100*(weights@hit.astype(float))/base).min()
     assert total+TOL>=T and rate+2e-7>=r,(i,name,tag,total,T,rate,r)
     return total,rate
    log('original',None,'joint',*checked(first),first)
    # Reduce the number of exact conditional searches. If any valid plan
    # avoids a site, that same plan is a response to loss of the site.
    for turn in range(3):
     if not need:break
     cost=np.isin(cols,list(need)).astype(float)
     js,_,n=c.model.solve(BUDGET,allowed,floor=floors,minimum=True,site_cost=cost)
     plan=encode(cols[js]);tot,rate=checked(plan)
     log('least_overlap',None,'joint',tot,rate,plan)
     last=len(need);need&=set(cols[js])
     assert len(need)==int(n)
     if len(need)==last:break
    # Every remaining indispensable site is checked again without the site.
    while need:
     gone=min(need)
     mask=allowed&(cols!=gone)
     state,value,rate,solution=meet(c,mask,weights,base,T,r)
     assert gone not in ids(solution)
     log('without_one',gone,state,value,rate,solution)
     if state=='joint':
      checked(solution)
      need&=ids(solution)
     else:
      impossible.add(gone);need.remove(gone)
    facts.append(dict(**common,robust=not impossible,state='robust' if not impossible else 'fragile',indispensable=len(impossible),indispensable_ids=encode(impossible)))
  if i%10==0:
   save(pd.DataFrame(facts),'withdrawal_cases_partial',L)
   save(pd.DataFrame(proofs),'withdrawal_plans_partial',L)
   print(i,len(proofs),round(time.monotonic()-st,1),flush=True)
 t=pd.DataFrame(facts)
 save(t,'withdrawal_cases');save(pd.DataFrame(proofs),'withdrawal_plans')
 assert len(t)==1600 and not t.duplicated(['rep','menu','promise']).any()
 q=t.groupby(['promise','menu','positive']).agg(trials=('rep','size'),feasible=('feasible','sum'),survive=('robust','sum'),median_essential=('indispensable','median'),maximum_essential=('indispensable','max'),site_losses=('indispensable','sum')).reset_index()
 save(q,'withdrawal_summary')
 print(q.to_string(index=False))
if __name__=='__main__':run()
