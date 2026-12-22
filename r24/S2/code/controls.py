"""Common target grid and group geography checks in each study population."""
from common import *
from optimizer import Problem,PTOL,TOL,ids
from profiles import ctx,recover
from collections import defaultdict
import sys,time
def response(model,v,r,t,permitted):
 if v is None or v.total+TOL<t:return None,'two_failed'
 if not permitted:return None,'no_positive_target'
 if model.ceiling[-3]+TOL<r*model.denom[-3]/100:return None,'list'
 s,status,cap=model.sparse_plan(v,r,t)
 return s,status
def run(city,spec='core',n=200):
 ref=read(city+'_'+spec+'_siting').query('menu=="O"').set_index('rep')
 d=recover(city if spec=='core' else city+'_'+spec)
 ls=[]
 st=time.monotonic()
 for i,c in ctx(city,d,('G','G1','G3','shift','buffer','locality'),n=n):
  refi=ref.loc[i]
  assert refi.openings==c.B and refi.n_candidates==len(c.candidates)
  for tag in c.menus:
   pr=Problem(c,tag);a=pr.solve()
   if tag=='O':assert abs(a.total-refi.total_at_open_max)<TOL
   base=tag in ('G','D','N','O')
   for f in ([.25,.50,.75] if base else [.50]):
    r=f*refi.rate_at_open_maximin
    pk=pr.at(a,r)
    mx=pk.total if pk else np.nan
    for frac in ([.9,.95] if base and f==.50 else [.9]):
     goal=frac*refi.total_at_open_max
     regime='list' if r>pr.rate+PTOL else 'budget' if pk is None else 'total' if mx+TOL<goal else 'joint'
     ev=r>1e-7 and pr.denom[-3]>0
     if tag=='O' and f==.50 and frac==.9:
      assert abs(mx-refi.max_at_floor)<TOL or pd.isna(mx) and pd.isna(refi.max_at_floor)
     if frac==.95 and x is not None and x.total+TOL>=goal:y,proof=x,'prior_witness'
     else:y,proof=response(pr,pk,r,goal,ev)
     if frac==.90:x=y
     ls.append(dict(city=city,scenario=spec,rep=i,menu=tag,k=c.K if tag!='O' else len(c.candidates),openings=c.B,floor_fraction=f,total_fraction=frac,
               required_rate=r,required_total=goal,positive=r>1e-7,ceiling_rate=pr.rate,max_at_floor=mx,attained_share=100*mx/refi.total_at_open_max,
               constraint=regime,two=regime=='joint',three=y is not None if ev else None,third_proof=proof,retained_sparse=float(prop(pr.ceiling[-3],refi.pool_sparse)),
               retained_dense=float(prop(pr.ceiling[-1],refi.pool_dense)),selected=pk.sites if pk else '',combined=y.sites if y else ''))
  if i%10==0:
   print(i,round(time.monotonic()-st,1),flush=True)
   save(pd.DataFrame(ls),city+'_'+spec+'_controls_partial',L)
 out=pd.DataFrame(ls)
 base=read(city+'_'+spec+'_siting')
 same=out.query("floor_fraction==.5 and total_fraction==.9").merge(base,on=['rep','menu'])
 assert len(same)==4*n and (same.two==same.joint).all()
 assert (same.loc[same.positive,'three']==same.loc[same.positive,'guarantee']).all()
 for keys,g in out[out.menu.isin(['D','G','N','O'])].groupby(['rep','menu']):
  z=g[g.total_fraction==.9].sort_values('floor_fraction')
  assert np.all(np.diff(z.two.astype(int))<=0)
  if z.positive.all():assert np.all(np.diff(z.three.astype(int))<=0)
 assert not out.duplicated(['rep','menu','floor_fraction','total_fraction']).any()
 save(out,city+'_'+spec+'_controls')
 print(out.groupby(['menu','floor_fraction','total_fraction'])[['two','three']].sum().to_string())
if __name__=='__main__':run(*sys.argv[1:])

