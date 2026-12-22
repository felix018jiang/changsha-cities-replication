"""Fixed-list refusal studies with different durations, population weights and settlement definitions."""
from common import *
from frontier import paired
from optimizer import Problem,TOL,PTOL,ids
from attain import attainable
from time import monotonic
from transfer_withdrawals import sites
import argparse
RULES=('O','N','D','G','SD','SN','RN')
def run(city,start=1,spec='rural960'):
 tag=city+('_policy' if spec=='rural960' else '_'+spec+'_refusal')
 s=read(city+'_'+spec+'_siting',dtype={'extra_code':str,'list_code':str}).set_index(['rep','menu'])
 def resume(group):
  if start==1:return []
  f=L/(tag+group+'_partial.csv')
  if not f.exists():return []
  return pd.read_csv(f,dtype={'selection':str,'list_code':str}).query('rep<@start').to_dict('records')
 plans=resume('_replies');totals=resume('_losses')
 def save_all(where,post):
  save(pd.DataFrame(totals),tag+'_losses'+post,where)
  if plans:save(pd.DataFrame(plans),tag+'_replies'+post,where)
 t=monotonic()
 for i,c,n,z,ref in paired(city,spec):
  if i<start:continue
  T=ref.total_required;rate=ref.rate_required
  for k in RULES:
   key=dict(city=city,rep=i,menu=k)
   p=Problem(c,k)
   allowed=set(c.candidates[c.menus[k]])
   needed=allowed.copy();count=0
   def write(initial,robust,missing,status):
    totals.append(dict(**key,target=T,rate=rate,positive=ref.positive_floor,
       openings=c.B,nominal=n,reserved=z,list_code=ids(allowed),initial=initial,
       robust=robust,plans=count,missing=missing,status=status))
   if not ref.positive_floor:
    write(None,None,None,'zero reference')
    continue
   def store(sol):
    nonlocal count,needed
    choose=sites(sol.sites)
    assert choose<=allowed and needed-choose
    assert sol.total+TOL>=T and min(sol.rate,sol.sparse)+PTOL>=rate
    plans.append(dict(**key,step=count,selection=ids(choose),total=sol.total,district=sol.rate,rural=sol.sparse))
    count+=1;needed &= choose
   def ask(v=None,avoid=()):
    ans,why=attainable(p,rate,T,True,avoid,v,timeout=1.8)
    if why=='unresolved':ans,why=attainable(p,rate,T,True,(),v,timeout=60.)
    assert why!='unresolved',(city,i,k,v)
    return ans,why
   if k in ('O','N','D','G'):
    row=s.loc[i,k]
    if row.guarantee:
     ix=np.flatnonzero(np.isin(c.candidates[p.sel],list(sites(row.extra_code))))
     q=p.check(ix)
    else:q=None
   else:q,reason=ask()
   if q is None:
    write(False,False,None,'initial failure');continue
   store(q)
   per=p.w[:,:-2];den=p.denom[:-2]
   unique=p.incidence.T@(per*(np.diff(p.incidence.indptr)==1)[:,None])
   cost=(unique/np.maximum(per.sum(0)-den*rate/100.,1.e-7)).max(axis=1)
   importance=dict(zip(c.candidates[p.sel],cost+(p.incidence.T@p.wgt)/max(T,1)))
   while needed:
    v=max(needed,key=lambda j:(importance[j],-j))
    r,why=ask(v,needed)
    if r is None:
     write(True,False,v,why);break
    store(r)
    assert v not in needed
   if not needed:write(True,True,None,'survives')
  if i%10==0:
   save_all(L,'_partial');print(city,i,len(plans),round(monotonic()-t,2),flush=True)
 assert len(totals)==1400
 save_all(R,'')
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('city');p.add_argument('--start',type=int,default=1)
 p.add_argument('--spec',default='rural960')
 a=p.parse_args();run(a.city,a.start,a.spec)
