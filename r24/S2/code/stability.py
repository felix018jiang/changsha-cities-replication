"""Re-use alternative Changsha comparisons. Identify a decisive lost venue or certify every reply."""
from common import *
from withdrawals import ids,encode,menus,groups,meet,BUDGET,TOL
from extensions import groups_of_draws
import sys,time
DESIGNS=['matched','pooled_matched','short630','short540','upto_one','all_meal','stations']
def run(tag):
 assert tag in DESIGNS
 st=time.monotonic()
 base=read('extensions',OLD/'results',dtype={'site_columns':str}).query("series==@tag").set_index(['rep','menu'])
 w=read('smod_weights',D).rural.values
 out=[];proof=[]
 ref=read('withdrawal_cases').set_index(['rep','promise','menu'])
 for rep,c in groups_of_draws(tag,200):
  if not rep and tag!='stations':continue
  menu=menus(c,c.cap)
  cols=np.flatnonzero(c.held)
  H,den=groups(c)
  observed=base.loc[(rep,'open')]
  T,r=observed.required_total,observed.required_rate
  for promise in (['two','rural'] if tag in ('matched','pooled_matched','upto_one','all_meal') else ['two']):
   if promise=='rural':
    use=(c.d.foot.getnnz(axis=1)>0)&(c.z>0)
    H=np.vstack([H,w[use]]);den=np.r_[den,w[c.z>0].sum()]
   targets=list(zip(H,r*den/100))+[(c.w,T)]
   for k in ('open','nominated','addresses','grouped'):
    mask=menu[k];allowed=set(cols[mask])
    key=dict(series=tag,rep=rep,promise=promise,menu=k)
    a=base.loc[(rep,k)]
    if promise=='two':
     status,value,rate,which=a.state,a.maximum_at_floor,a.achieved_minimum,a.site_columns
    else:
     status,value,rate,which=meet(c,mask,H,den,T,r)
    initial=status=='joint'
    gone=None;stage=0;failed=False
    def add(missing,status,v,q,option):
     nonlocal stage
     proof.append(dict(**key,step=stage,absent=missing,status=status,total=v,rate=q,sites=option))
     stage+=1
    add(None,status,value,rate,which)
    if initial:
     assert a.state=='joint'
     present=ids(which)
     assert present<=allowed and len(present)<=BUDGET and present
     while present:
      missing=min(present)
      ok=mask&(cols!=missing)
      cost=np.isin(cols,list(present)).astype(float)
      try:
       js,hit,best=c.model.solve(BUDGET,ok,floor=targets,minimum=True,site_cost=cost)
       used=set(cols[js])
       assert used<=allowed and missing not in used and len(used)<=BUDGET
       v=c.w[hit].sum()
       f=np.min(100*H[:,hit].sum(1)/den)
       assert v+TOL>=T and f+2e-7>=r
       add(missing,'joint',v,f,encode(used));present&=used
      except RuntimeError as exc:
       if 'infeasible' not in str(exc).lower():raise
       s,y,f,v=meet(c,ok,H,den,T,r)
       add(missing,s,y,f,v)
       if s=='joint':
        assert missing not in ids(v)
        present&=ids(v)
        continue
       failed=True;gone=missing
       break
    robust=initial and not failed
    if tag=='matched':
     b=ref.loc[(rep,promise,k)]
     assert b.feasible==initial and b.robust==robust,(key,initial,robust,b)
    out.append(dict(**key,rate=r,total=T,positive=r>1e-7,initial=initial,robust=robust,decisive=gone,records=stage,n_review=len(allowed),list_code=encode(allowed)))
  if rep%20==0:print(tag,rep,round(time.monotonic()-st,2),len(proof),flush=True)
 z=pd.DataFrame(out)
 p=pd.DataFrame(proof)
 assert not z.duplicated(['rep','promise','menu']).any() and z['records'].sum()==len(p)
 save(z,tag+'_stability');save(p,tag+'_replies')
 stats=z.groupby(['series','promise','positive','menu']).agg(trials=('rep','size'),feasible=('initial','sum'),robust=('robust','sum')).reset_index()
 save(stats,tag+'_stability_summary')
 print(stats[stats.positive].to_string(index=False))
if __name__=='__main__':
 for tag in sys.argv[1:] or DESIGNS:run(tag)
