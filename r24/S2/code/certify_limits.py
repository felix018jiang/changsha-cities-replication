"""Check both benchmark ceilings and every conditional municipal maximin.

Use --repair only on freshly computed data. It replaces a suboptimal entry by
a better witnessed union and continues until an independent integer upper
bound certifies that the post-screening joint rate cannot improve by EPS.
Rebuild dependent summaries whenever replacements occur.
"""
from common import *
from check_portable import verify,close,decode
from upper_integer import solve,BetterPlan
from independent_bound import one
from time import monotonic
import argparse,sys,shutil
EPS=5.e-7
def process(city,spec='rural',repair=False,timeout=12.,workers=2):
 begin=monotonic()
 tag=city+'_'+spec
 only=spec in ('rural960','districtweights','districtunion','zone7','zoneouter','zonedraw')
 if only:assert not repair
 benchmark=tag if only else city+'_walk'
 s=None if only else read(tag+'_frontier',dtype={'selected':str,'list_code':str}).set_index(['rep','menu'])
 rates=read(benchmark+'_rate_witness',dtype={'selected':str}).query('menu=="O"').set_index('rep')
 src=read(benchmark+'_siting').query('menu=="O"').set_index('rep')
 cert=[];improved=[];failures=[]
 assert only or (len(s)==1400 and s.index.is_unique)
 def check(rep,choices,A,w,den,target,B,from_set,attained):
  wt=w[:,-3:].sum(1)
  by=w[:,:-3]
  groups=den[:-2]
  joint=np.column_stack([w[:,:-2],wt])
  T=target.total_at_open_max
  F=target.rate_at_open_maximin
  y=.9*T
  close(T,src.loc[rep,'total_at_open_max']);close(F,src.loc[rep,'rate_at_open_maximin'],3.e-7)
  close(attained(target.best_code,'O').total,T)
  close(attained(rates.loc[rep,'selected'],'O').district,F,3.e-7)
  def probe(k,metric,frame,threshold):
   # Analytic reach and top-B bounds precede the integer check.
   pool=choices[k]
   full=from_set(tuple(sorted(pool)))
   live=threshold>1e-7
   demand=threshold[live]-1.e-7
   sel=frame[:,live]
   reach=sel[full.freq>0].sum(0)
   upper=(reach/demand).min()
   if upper<1-1.e-8:how='reach ceiling'
   else:
    counts=A[:,sorted(pool)].astype(float).T@sel
    upper=(np.sort(counts,axis=0)[-B:].sum(0)/demand).min()
    if upper<1-1.e-8:how='opening ceiling'
    else:
     try:how,upper=solve(A,pool,frame,threshold,B,seconds=timeout,workers=workers)
     except RuntimeError:
      try:how,upper=solve(A,pool,frame,threshold,B,seconds=timeout*5,workers=max(3,workers))
      except RuntimeError:
       print('Fallback',city,spec,rep,k,metric,flush=True)
       try:how,upper=one(A,pool,frame,threshold,B,seconds=80.)
       except RuntimeError as e:
        failures.append(dict(rep=rep,menu=k,metric=metric,state=str(e)))
        save(pd.DataFrame(failures),tag+'_deferred',L)
        return 'unresolved'
   cert.append(dict(city=city,scenario=spec,rep=rep,menu=k,comparison=metric,check=how,bound=upper))
   return how
  if spec=='rural' or only:
   try:
    probe('O','total',wt[:,None],np.r_[T+1.e-4])
    probe('O','district',np.column_stack([by,wt]),np.r_[den[:-3]*(F+1.e-6)/100.,0.])
   except BetterPlan as e:
    alt=from_set(e.selected);print('New benchmark',city,spec,rep,T,F,alt.total,alt.district,e.selected,flush=True);raise
  if only:
   if rep%25==0:print(city,spec,rep,len(cert),round(monotonic()-begin,2),flush=True)
   return
  for k in ['G','D','N','O','SD','SN','RN']:
   key=rep,k
   row=s.loc[key].copy()
   assert set(decode(row.list_code))==set(choices[k])
   close(row.target,y);close(row.reference,F,3.e-7)
   if not row.success:
    probe(k,'below total',wt[:,None],np.r_[y])
    continue
   value=attained(row.selected,k,B,y,row.rate,True)
   close(row.rate,min(value.sub,value.district),3.e-7)
   old=float(row.rate);floor=old;better=None
   for level in range(100):
    try:
     how=probe(k,'common rate',joint,np.r_[groups*(floor+EPS)/100.,y])
     break
    except BetterPlan as e:
     alternative=from_set(e.selected)
     update=float(min(alternative.sub,alternative.district))
     assert update>floor+EPS*.75 and alternative.total>=y-3.e-5
     better=e.selected;floor=update;value=alternative
   else:raise RuntimeError((city,spec,rep,k,'slow convergence'))
   if better is not None:
    change=dict(city=city,scenario=spec,rep=rep,menu=k,initial=old,revised=floor,delta=floor-old,
      old_order_total=row.total,revised_total=value.total,rounds=level,evidence=how)
    print('Updated',change,flush=True)
    improved.append(change)
    save(pd.DataFrame(improved),tag+'_revisions',L)
    changes=dict(selected=' '.join(map(str,better)),total=value.total,district=value.district,settlement=value.sub,rate=floor)
    for j,x in changes.items():s.at[key,j]=x
   if repair and how!='unresolved':
    s.at[key,'upper']=min(floor+EPS,row.ceiling)
    s.at[key,'proof']=how
    s.at[key,'complete']=True
  if rep%10==0:
   print(city,spec,rep,len(cert),len(improved),len(failures),round(monotonic()-begin,2),flush=True)
   save(pd.DataFrame(cert),tag+'_bounds_partial',L)
 verify(city,spec,callback=check)
 assert not failures,failures
 assert repair or not improved,improved
 assert len(cert)==(400 if only else 1800 if spec=='rural' else 1400)
 if repair:
  raw=R/(tag+'_frontier.csv')
  preserve=L/(tag+'_before_audit.csv')
  if not preserve.exists():shutil.copyfile(raw,preserve)
  if improved:
   save(pd.DataFrame(improved),tag+'_numerical_audit')
  temp=L/(tag+'_after_audit.csv')
  s.reset_index().to_csv(temp,index=False,float_format='%.14g')
  temp.replace(raw)
 out=pd.DataFrame(cert)
 save(out,tag+'_bounds_checked')
 dump({'total':len(out),'method':{k:int(v) for k,v in out.check.value_counts().items()}},V/(tag+'_bounds.json'))
 print(out.groupby(['comparison','check']).size(),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('city')
 p.add_argument('scenario',nargs='*')
 p.add_argument('--repair',action='store_true')
 p.add_argument('--timeout',type=float,default=12)
 p.add_argument('--workers',type=int,default=2)
 a=p.parse_args()
 for spec in a.scenario or ['rural','walk']:process(a.city,spec,a.repair,a.timeout,a.workers)
