"""Rediscover optimal rate witnesses, without an optimisation over the rate.
Only the published fixed targets, total opportunities and candidate membership are used.
"""
from common import *
from profiles import recover,ctx
from optimizer import Problem,PTOL,TOL
import time,sys
from attain import attainable
def run(city,spec):
 s=read(city+'_'+spec+'_siting').set_index(['rep','menu'])
 d=recover(city if spec=='core' else city+'_'+spec)
 z=[];st=time.monotonic()
 for i,c in ctx(city,d):
  for k in c.menus:
   a=s.loc[i,k];r=a.max_rate
   if pd.isna(r):continue
   p=Problem(c,k)
   if r<=1e-10:v=p.check([])
   else:
    v,status=attainable(p,max(0.,r-1.e-8),order=True)
    if v is None:
     v,status=attainable(p,max(0.,r-1.e-7),order=False)
    if v is None:
     print('Re-solve original model',city,spec,i,k,status,flush=True)
     v=p.solve('rate')
   assert v and abs(v.rate-r)<=PTOL+1.e-7,(city,i,spec,k,r,v and v.rate)
   z.append(dict(city=city,scenario=spec,rep=i,menu=k,optimum=r,attained=v.rate,total=v.total,selected=v.sites))
  if i%25==0:print(city,spec,i,round(time.monotonic()-st,1),flush=True)
 x=pd.DataFrame(z)
 assert len(x)==s.max_rate.notna().sum()
 save(x,city+'_'+spec+'_rate_witness')
if __name__=='__main__':
 for spec in sys.argv[2:] or ['walk','core','age','rural']:run(sys.argv[1],spec)
