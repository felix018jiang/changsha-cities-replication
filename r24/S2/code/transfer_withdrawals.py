"""Worst-case one refusal, selection after screening. Classifications, not probabilities."""
from common import *
from frontier import paired
from optimizer import Problem,PTOL,TOL,ids
from attain import attainable
from time import monotonic
import argparse
rules=('O','G','D','N','SN','SD','RN')
def sites(s):
 return {int(j) for j in str(s).split()} if not pd.isna(s) else set()
def study(city,start=1,end=200,experiment=False):
 stem=city+'_transfer'
 t0=monotonic()
 c0=read(city+'_rural_controls',dtype={'selected':str,'combined':str}).query('total_fraction==.9').set_index(['rep','menu','floor_fraction'])
 r0=read(city+'_rural_reserve',dtype={'selected':str,'three_plan':str}).query('total_fraction==.9').set_index(['rep','menu','floor_fraction'])
 f0=read(city+'_rural_frontier',dtype={'selected':str}).set_index(['rep','menu'])
 nm=stem+('_trial' if experiment else '')
 names=('_losses','_alternatives')
 def restore(file):
  if start==1:return []
  return read(nm+file+'_partial',L,dtype={'sites':str}).query('rep<@start').to_dict('records')
 rows=restore(names[0]);plans=restore(names[1])
 def flush(where,extra):
  for data,name in zip((rows,plans),names):
   if data:save(pd.DataFrame(data),nm+name+extra,where)
 for i,c,left,filled,ref in paired(city,'rural'):
  if i<start:continue
  if i>end:break
  T=ref.total_at_open_max*.9
  R0=ref.rate_at_open_maximin
  menus={k:Problem(c,k) for k in rules}
  def source(k,m,r,extra):
   if k not in ('RN','SD','SN'):
    x=c0.loc[i,k,m]
    v,trial=(x.three,x.combined) if extra else (x.two,x.selected)
    return bool(v),sites(trial)
   if k in ('SD','SN'):
    x=r0.loc[i,k,m]
    v,trial=(x.three,x.three_plan) if extra else (x.two,x.selected)
    return bool(v),sites(trial)
   a=f0.loc[i,k]
   if a.success and a.rate>=r:return True,sites(a.selected)
   if extra and (not a.success or a.upper+PTOL<r):return False,set()
   v,why=ask(menus[k],r,extra,None,())
   return v is not None,sites(v.sites) if v is not None else set()
  def ask(p,r,extra,j,avoid):
   z,h=attainable(p,r,T,extra,avoid,j,timeout=2)
   if h=='unresolved':
    z,h=attainable(p,r,T,extra,None,j,timeout=55)
   assert h!='unresolved',(i,j,c.B)
   return z,h
  if ref.positive_floor:assert c.den[-3]>0
  retained={k:[] for k in rules}
  for tag,m,extra in [('rural_half',.5,True),('rural_quarter',.25,True),('district_half',.5,False)]:
   r=R0*m
   reason=None
   for k in rules:
    p=menus[k];allow=set(c.candidates[c.menus[k]])
    key=dict(rep=i,city=city,standard=tag,menu=k)
    def detail(state,initial=None,robust=None,gone=None,n=0):
     rows.append(dict(**key,quota=len(allow),openings=c.B,target=T,rate=r,positive=ref.positive_floor,
                      initial=initial,robust=robust,state=state,absent=gone,plans=n))
    if not ref.positive_floor:
     detail('zero floor');continue
    feasible,nominal=source(k,m,r,extra)
    if not feasible:
     detail('initial failure',False,False)
     continue
    if reason is not None:
     assert reason in allow
     # A district-only witness can differ from the plan maximising the common
     # district and rural floor. Preserve the plan actually used for this check.
     if k=='RN' and not extra and f0.loc[i,k].rate<r:
      ix=np.flatnonzero(np.isin(c.candidates[p.sel],list(nominal)))
      stat=p.check(ix)
      assert nominal<=allow and reason in nominal and stat.total+TOL>=T and stat.rate+PTOL>=r
      plans.append(dict(**key,step=0,sites=ids(nominal),gain=stat.total,district=stat.rate,rural=stat.sparse))
      detail('same as open',True,False,reason,1)
     else:detail('same as open',True,False,reason)
     continue
    count=0;need=allow.copy();known=set()
    def keep(selection,required=True):
     nonlocal count,need
     canonical=ids(selection)
     if canonical in known or not selection or not selection<=allow or len(selection)>c.B:return
     if not need-selection:return
     ix=np.flatnonzero(np.isin(c.candidates[p.sel],list(selection)))
     assert len(ix)==len(selection)
     stats=p.check(ix)
     ok=stats.total+TOL>=T and stats.rate+PTOL>=r and (not extra or stats.sparse+PTOL>=r)
     if not ok:
      assert not required,(i,k,stats.rate,r,stats.total,T)
      return
     plans.append(dict(**key,step=count,sites=canonical,gain=stats.total,district=stats.rate,rural=stats.sparse))
     need &= selection;count+=1;known.add(canonical)
     if selection not in retained[k]:retained[k].append(selection)
    keep(nominal)
    assert count
    for pool in (k,'O'):
     for a in retained[pool]:keep(a,False)
    if not need:
     detail('survives',True,True,n=count);continue
    # Focus first on the largest single-provider contributions to pressured targets.
    denom=p.denom[:-2] if extra else p.denom[:-3]
    weights=p.w[:,:-2] if extra else p.w[:,:-3]
    unique=p.incidence.T@(weights*(np.diff(p.incidence.indptr)==1)[:,None])
    critical=(unique/np.maximum(weights.sum(0)-denom*r/100,1.e-7)).max(axis=1)
    prizes=p.incidence.T@p.wgt
    importance=dict(zip(c.candidates[p.sel],critical+prizes/max(T,1)))
    lost=None;h=''
    while need:
     j=max(need,key=lambda v:(importance[v],-v))
     v,h=ask(p,r,extra,j,need)
     if v is None:
      lost=j
      if k=='O':reason=j
      break
     keep(sites(v.sites))
     assert j not in need
    if lost is None:detail('survives',True,True,n=count)
    else:detail(h,True,False,lost,count)
  if i%5==0:
   print(city,i,round(monotonic()-t0,2),len(plans),flush=True)
   flush(L,'_partial')
 flush(L if experiment else R,'')
 df=pd.DataFrame(rows)
 assert len(df)==end*len(rules)*3
 print(df[df.positive].groupby(['standard','menu'])[['initial','robust']].sum().to_string())
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('city');a.add_argument('--start',type=int,default=1)
 a.add_argument('--end',type=int,default=200);a.add_argument('--trial',action='store_true')
 args=a.parse_args();study(args.city,args.start,args.end,args.trial)
