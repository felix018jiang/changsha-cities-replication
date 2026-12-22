"""Rebuild capacity comparisons, including zero benchmarks and all deletion tests."""
from common import *
from check_portable import decode,close,verify
from independent_bound import one
from upper_integer import solve
import time,sys
def run(city):
 base=read(city+'_transfer_losses')
 names=['O','G','D','N','SD']
 stem=city+'_scale_';info=read(stem+'design').set_index('condition')
 cap=int(base.openings.min());assert base.openings.max()==cap
 q=base.loc[base.menu.eq('D'),'quota'].iloc[0]
 count=read(city+'_directory_by_code')
 places=(V/'profiles' if (V/'profiles').exists() else D/'profiles')
 with np.load(places/(city+'_rural.npz')) as z:d=len(z['labels'])
 first=max(cap,min(q,d));end=max(cap,min(q,d*2))
 design={'base':(cap,cap),'one':(first,first),'slack':(end,first),'two':(end,end)}
 assert len(info)==4
 for condition,(B,u) in design.items():
  note=info.loc[condition]
  assert note.city==city and note.openings==B and note.reference==u and note.nominal==cap and note.districts==d and note.reviews==q
 changes=set(design.values())-{(cap,cap)}
 age=read(city+'_rural_siting').query("menu=='O'").set_index('rep')
 old=base.query("standard!='rural_quarter' and menu in @names").copy()
 old['rural']=old.standard.eq('rural_half')
 assert len(old)==200*len(names)*2
 cols=['rep','menu','rural','positive','initial','robust']
 old=old[cols].assign(openings=cap,reference=cap)
 cert=[]
 t0=time.monotonic()
 if changes:
  m=read(stem+'benchmarks',dtype={'best':str,'equal':str}).set_index(['rep','reference'])
  b=read(stem+'tests').set_index(['rep','openings','reference','menu','rural'])
  assert len(m)==200*len({u for B,u in changes}-{cap}) and m.index.is_unique
  assert len(b)==200*len(changes)*2*len(names) and b.index.is_unique
  f=R/(stem+'plans.csv')
  plans={} if not f.exists() else {k:list(t.itertuples()) for k,t in read(f.stem,dtype={'selection':str}).groupby(b.index.names)}
  assert sum(map(len,plans.values()))==b.plans.sum()
  def visit(i,choices,A,w,den,target,budget,output,attained):
   assert cap==budget and len(choices['D'])==q and len(den)-3==d
   allw=w[:,-3:].sum(1)
   def audit(test,group,B,u,weights,goal,k='O',third=False):
    if np.any(weights[A[:,sorted(group)].getnnz(axis=1)>0].sum(0)+1.e-6<goal):method='reach ceiling';up=None
    else:
     try:method,up=one(A,group,weights,goal,B,seconds=5.)
     except RuntimeError:method,up=solve(A,group,weights,goal,B,seconds=60.)
    cert.append(dict(city=city,rep=i,test=test,openings=B,reference=u,menu=k,rural=third,method=method,upper=up))
   goals={cap:(target.total_required,target.rate_required)}
   for u in sorted({p for _,p in changes}-{cap}):
    h=m.loc[i,u]
    v=attained(h.best,'O',u);x=attained(h.equal,'O',u)
    close(v.total,h.total);close(x.district,h.rate,3.e-7)
    assert v.total+4.e-5>=target.total_at_open_max and x.district+3.e-7>=target.rate_at_open_maximin
    audit('max total',choices['O'],u,u,allw[:,None],np.r_[h.total+.0001])
    audit('best district',choices['O'],u,u,np.column_stack([w[:,:-3],allw]),np.r_[den[:-3]*(h.rate+1.e-6)/100,0.])
    goals[u]=(.9*h.total,.5*h.rate)
   for B,u in sorted(changes):
    T,r=goals[u]
    for k in names:
     for third in [False,True]:
      key=(i,B,u,k,third);row=b.loc[key]
      assert row.city==city and row.positive==(r>1.e-7)
      close(row.total_required,T);close(row.rate_required,r,3.e-7)
      answers=plans.get(key,[]);assert len(answers)==row.plans
      if not row.positive:
       assert row.status=='zero floor' and not answers and pd.isna(row.initial) and pd.isna(row.robust)
       continue
      assert bool(row.initial)==bool(answers)
      group=set(choices[k]);common=group.copy()
      for j,y in enumerate(answers):
       assert y.city==city and y.step==j
       actual=attained(y.selection,k,B,T,r,third)
       close(y.gain,actual.total);close(y.district,actual.district,3.e-7);close(y.settlement,actual.sub,3.e-7)
       common.intersection_update(decode(y.selection))
      if row.robust:
       assert row.initial and not common and row.status=='survives' and pd.isna(row.missing)
       continue
      if row.initial:
       assert row.missing in common
       group.remove(int(row.missing))
      else:assert pd.isna(row.missing)
      j=-2 if third else -3
      audit('one loss' if row.initial else 'initial',group,B,u,np.column_stack([w[:,:j],allw]),np.r_[den[:j]*r/100,T],k,third)
   if i%50==0:print(city,i,len(cert),round(time.monotonic()-t0,2),flush=True)
  verify(city,'rural',callback=visit)
  total=pd.concat([old,b.reset_index()[list(old)]],ignore_index=True)
  if cert:save(pd.DataFrame(cert),stem+'proofs')
 else:total=old
 out=[]
 for condition,(B,u) in design.items():
  z=total[(total.openings==B)&(total.reference==u)]
  assert len(z)==200*len(names)*2
  ref=z.loc[z.menu.eq('O')].set_index(['rep','rural'])
  for k in names:
   for t in [False,True]:
    a=z[(z.menu==k)&(z.rural==t)].set_index('rep').sort_index()
    assert len(a)==200 and a.index.is_unique
    cmp=[ref.xs(t,level='rural')]
    if t:cmp.append(z[(z.menu==k)&(~z.rural)].set_index('rep'))
    if condition=='one':cmp.append(total[(total.openings==end)&(total.reference==first)&(total.menu==k)&(total.rural==t)].set_index('rep'))
    for h in cmp:
     x=h.reindex(a.index)
     assert np.array_equal(x.positive,a.positive)
     for v in ['initial','robust']:assert (a[v].eq(True)<=x[v].eq(True)).all()
    out.append(dict(city=city,condition=condition,menu=k,rural=t,districts=d,original=cap,openings=B,reference=u,reviews=q,
       positive=a.positive.sum(),initial=a.initial.eq(True).sum(),robust=a.robust.eq(True).sum()))
 z=pd.DataFrame(out);save(z,stem+'summary')
 print(z.query("menu=='O'").to_string(index=False))
if __name__=='__main__':
 for c in sys.argv[1:]:run(c)
