"""Descriptive, unbalanced candidate sets using bands of directory years."""
from common import *
from profiles import recover,allocate,layout
from optimizer import Problem,ids,PTOL,TOL
from reserve import add_menus
from attain import attainable
import sys
def calc(city):
 d=recover(city+'_rural');y=read(city+'_record_years',D)
 assert y.site.tolist()==list(range(d.cover.shape[1]))
 regions={'G':layout(d,'G')}
 summary=[];trials=[];choices=[];proofs=[]
 seq=['O','D','N','G','SD']
 for date in ['first','last']:
  year=y[date].to_numpy()
  for label,held in [('year2024',year==2024),('from2024',year>=2024),('from2025',year>=2025)]:
   key=dict(city=city,member=date,cohort=label)
   c=allocate(d,held,regions);add_menus(d,held,c)
   full=Problem(c,'O')
   mx=full.solve();eq=full.solve('rate')
   assert mx.total>0 and eq is not None
   F=eq.rate;T=.9*mx.total
   assert (F>1.e-7)==full.district_presence()
   start=dict(**key,districts=len(d.labels),baseline=int((~held).sum()),candidates=int(held.sum()),reviews=c.K,openings=c.B,
    from_districts=len(set(d.district[held])),can_reach=int((full.ceiling[:-3]>0).sum()),
    uncovered=c.den[-3:].sum(),rural=c.den[-3],maximum=mx.total,maximin=F,positive=F>1.e-7,best_total=mx.sites,best_minimum=eq.sites)
   summary.append(start)
   print(city,date,label,c.K,c.B,'districts',start['can_reach'],'/',len(d.labels),'floor',round(F,6),flush=True)
   for k in seq:
    p=Problem(c,k);allowed=set(c.candidates[c.menus[k]])
    part=dict(**key,menu=k)
    choices.append(dict(**part,selected=ids(allowed),districts=int((p.ceiling[:-3]>0).sum()),
       rural_reach=p.ceiling[-3],urban_reach=p.ceiling[-1],rural_pct=float(prop(p.ceiling[-3],full.ceiling[-3])),
       centre_pct=float(prop(p.ceiling[-1],full.ceiling[-1]))))
    for tag in ('district','rural'):
     info=dict(**part,promise=tag)
     if F<=1.e-7:
      trials.append(dict(**info,initial=None,survives=None,failed=None,n=0))
      continue
     need=allowed.copy();count=0;missing=-1
     while need:
      ask=None if count==0 else min(need)
      plan,how=attainable(p,F*.5,T,tag=='rural',list(need),ask,timeout=3)
      if how=='unresolved':
       plan,how=attainable(p,F*.5,T,tag=='rural',None,ask,timeout=100)
      assert how!='unresolved'
      if plan is None:
       if count:missing=ask
       break
      sel={int(v) for v in plan.sites.split()}
      assert sel<=allowed and ask not in sel and len(sel)<=c.B and sel
      assert plan.total+TOL>=T and plan.rate+PTOL>=F*.5 and (tag=='district' or plan.sparse+PTOL>=F*.5)
      proofs.append(dict(**info,step=count,sites=ids(sel),total=plan.total,rate=plan.rate,rural=plan.sparse))
      need&=sel;count+=1
     trials.append(dict(**info,initial=count>0,survives=not need,failed=missing if missing>=0 else None,n=count))
 save(pd.DataFrame(summary),city+'_date_sets');save(pd.DataFrame(choices),city+'_date_menus')
 save(pd.DataFrame(trials),city+'_date_limits');save(pd.DataFrame(proofs,columns=['city','member','cohort','menu','promise','step','sites','total','rate','rural']),city+'_date_plans')
if __name__=='__main__':
 for city in sys.argv[1:]:calc(city)
