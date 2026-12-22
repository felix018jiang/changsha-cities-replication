"""Allocate a review share by origin, prior to selecting addresses by district or total."""
from common import *
from profiles import recover,allocate,draw_list,assignment,top
from optimizer import ids,Problem,TOL,PTOL
from controls import response
import sys,time
def add_menus(d,held,c):
 gap=~(d.cover@~held)
 by=(d.air[gap].T@d.mass[gap])[held]
 city=c.scores;assert np.allclose(by[:,-3:].sum(axis=1),city)
 n=int(np.floor(.5+c.K*c.den[-3]/c.den[-3:].sum()))
 count=by[:,-3]
 first=top(count)[:n];first=first[count[first]>0]
 unclaimed=np.setdiff1d(np.arange(len(count)),first,assume_unique=False)
 assert len(unclaimed)>=c.K-len(first)
 score=c.scores[unclaimed]
 def complete(nominate):
  pool=set()
  if nominate:
   for cols,slots in zip(by[unclaimed,:-3].T,assignment(c.den[:-3],c.K-len(first))):
    pool.update(j for j in top(cols)[:slots] if cols[j]>0)
  for j in top(score):
   if len(pool)==c.K-len(first):break
   pool.add(j)
  chosen=np.sort(np.r_[first,unclaimed[sorted(pool)]])
  assert len(np.unique(chosen))==c.K
  return chosen
 c.menus.update(SN=complete(True),SD=complete(False))
 return n,len(first)
def run(city,spec):
 d=recover(city+'_'+spec)
 path=R/(city+'_'+spec+'_controls.csv')
 if not path.exists():raise RuntimeError('Complete target checks first.')
 base=read(path.stem).set_index(['rep','menu','floor_fraction','total_fraction'])
 orig=read(city+'_'+spec+'_siting').query('menu=="O"').set_index('rep')
 output=[]
 st=time.monotonic()
 for i,h in draw_list(d.district,20261217+META[city][0]):
  c=allocate(d,h,{})
  rate=orig.loc[i].rate_at_open_maximin;T=orig.loc[i].total_at_open_max
  slots,filled=add_menus(d,h,c)
  for screen in ('SN','SD'):
   prior=screen[-1]
   p=Problem(c,screen);a=p.solve()
   assert a.total<=T+TOL
   for f,totals in [(0.25,[.90]),(.5,[.90,.95]),(.75,[.90])]:
    r=rate*f
    v=p.at(a,r)
    for frac in totals:
     b=base.loc[i,prior,f,frac]
     ref=base.loc[i,'O',f,frac]
     q=T*frac
     assert abs(b.required_rate-r)<1e-6 and abs(b.required_total-q)<TOL
     flag=v is not None and v.total+TOL>=q
     ok=r>1.e-7 and p.denom[-3]>0
     if not ok:three,certificate=None,'no_positive_target'
     elif not ref.three:three,certificate=None,'unattainable_open'
     else:three,certificate=response(p,v,r,q,ok)
     assert not flag or ref.two
     if three is not None:assert flag and ref.three and three.sparse+PTOL>=r
     output.append(dict(city=city,scenario=spec,rep=i,menu=screen,compare=prior,review=c.K,opening_cap=c.B,floor_fraction=f,total_fraction=frac,rate=r,target=q,
       positive=ok,reserved=slots,filled=filled,replaced=len(set(c.menus[screen])-set(c.menus[prior])),
       old_two=b.two,two=flag,open_two=ref.two,old_three=b.three if ok else None,three=three is not None if ok else None,open_three=ref.three if ok else None,
       sparse_shared=float(prop(p.ceiling[-3],orig.loc[i].pool_sparse)),max_at_floor=None if v is None else v.total,
       list_code=ids(c.candidates[c.menus[screen]]),selected=v.sites if v is not None else '',three_plan=three.sites if three is not None else '',proof=certificate))
  if i%25==0:
   print(i,round(time.monotonic()-st,2),flush=True)
   save(pd.DataFrame(output),city+'_'+spec+'_reserve_partial',L)
 out=pd.DataFrame(output)
 assert len(out)==1600
 save(out,city+'_'+spec+'_reserve')
 rows=[]
 for (u,v,t),a in out.groupby(['menu','floor_fraction','total_fraction']):
  g=a[a.positive]
  def delta(column):
   old=g['old_'+column].astype(bool);new=g[column].astype(bool)
   return {column+'_base':int(old.sum()),column+'_reserve':int(new.sum()),column+'_gained':int((~old&new).sum()),column+'_lost':int((old&~new).sum()),column+'_ceiling':int(g['open_'+column].astype(bool).sum())}
  rows.append(dict(city=city,scenario=spec,menu=u,floor_fraction=v,total_fraction=t,positive=len(g),median_reservation=g.reserved.median(),median_replaced=g.replaced.median(),median_retained=g.sparse_shared.median(),**delta('two'),**delta('three')))
 report=pd.DataFrame(rows)
 save(report,city+'_'+spec+'_res_summary')
 print(report.round(2).to_string(index=False))
if __name__=='__main__':run(*sys.argv[1:])
