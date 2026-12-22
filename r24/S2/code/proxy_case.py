"""Stress-test the historical benchmarks with a fixed extra baseline.
Split a published access profile only at the point of an additional meal option.
"""
from common import *
from withdrawals import encode,data,context,splits,menus,groups,meet,BUDGET,TOL
from equity import maximin
from design import circle,matrix
from types import SimpleNamespace
from time import monotonic
import sys

def augment(n):
 x=data()
 w=read('proxy_profile',D)
 r=read('smod_weights',D)
 np.testing.assert_allclose(w.weight,x.pop,rtol=0,atol=1.e-7)
 np.testing.assert_allclose(r.rural,w.rural,rtol=0,atol=1.e-7)
 add=w['extra'+str(n)].values
 assert np.all(add>=0)&np.all(add<=w.weight.values)
 part=add/w.weight.values
 region=w['rural_extra'+str(n)].values
 residual=r.rural.values-region
 assert (residual>=-1.e-8).all()
 assert (residual<=x.pop*(1-part)+1.e-7).all()
 a=np.flatnonzero(part<1);b=np.flatnonzero(part>0);idx=np.r_[a,b]
 y=SimpleNamespace(**vars(x))
 for key in ('g','home','types','foot','air'):
  setattr(y,key,getattr(x,key)[idx])
 y.pop=np.r_[x.pop[a]*(1-part[a]),x.pop[b]*part[b]]
 y.existing=(np.arange(len(idx))>=len(a))|x.existing[idx]
 assert y.pop.min()>0 and abs(y.pop.sum()-x.pop.sum())<1.e-6
 return y,np.r_[np.maximum(residual[a],0.),region[b]],x

def run(limit=200):
 frame=read('recruitment_groups',D,dtype={'members':str},keep_default_na=False)
 lead=matrix(frame[frame['mode']=='lead'].members,566).toarray()
 orig=read('extensions',OLD/'results').query("series=='matched' and menu=='open'").set_index('rep')
 t=monotonic();bench=[];plans=[]
 for n in (6,14):
  d,rural,baseline=augment(n)
  for i,held in splits():
   if i>limit:break
   z=context(baseline,held)
   c=context(d,held);h,den=groups(c)
   cols=np.flatnonzero(held);v=menus(c,c.cap)
   key=dict(proxies=n,rep=i)
   head=dict(**key,n=c.cap,original_n=z.cap,additional_meal=z.m.sum()-c.m.sum(),
      additional_priority=z.z.sum()-c.z.sum(),additional_passage=int((~z.passage&c.passage).sum()))
   assert c.cap<=z.cap and (~c.passage&z.passage).sum()==0
   def witness(name,m):
    js,a,tot=c.model.solve(BUDGET,m)
    roof,rate,best=maximin(c.model,h,den,m,BUDGET,incumbent=a)
    state,achieved,rt,ids=meet(c,m,h,den,0,rate)
    assert state=='joint' and abs(achieved-best)<TOL and abs(rt-rate)<2.e-7
    head.update({name+'_review':encode(cols[m]),name+'_max':encode(cols[js]),name+'_min':ids,
                 name+'_total':tot,name+'_rate':rt})
    return tot,rt
   p,a=witness('A',v['inventory'])
   q,b=witness('B',v['circles'])
   T=max(p,q);r=max(a,b)
   conflict=q>p+TOL and a>b+1.e-7
   O=orig.loc[i];assert z.cap==O.paired_reviews
   row=dict(**key,target=T,rate=r,conflict=conflict,positive=r>1.e-7,
            original_positive=O.required_rate>1.e-7,original_conflict=O.higher_B_total_lower_floor)
   bench.append(dict(**head,**{k:l for k,l in row.items() if k not in key}))
   use=(d.foot.getnnz(axis=1)>0)&(c.z>0)
   extra=np.vstack([h,rural[use]])
   base=np.r_[den,rural[c.z>0].sum()]
   B=lead[:,held]
   leadlist=circle(np.where(B,c.score,-1.).max(axis=1),B,c.cap,last=c.score)[0]
   for name,m in [('G',v['grouped']),('L',leadlist),('D',v['addresses']),('N',v['nominated']),('O',v['open'])]:
    status,_,_,a1=meet(c,m,h,den,T,r)
    s2,_,_,b1=meet(c,m,extra,base,T,r) if status=='joint' else ('no pair',0,0,'')
    plans.append(dict(**row,menu=name,review=encode(cols[m]),two=status=='joint',three=s2=='joint',pair=a1,triple=b1))
   if i%20==0:print(n,i,round(monotonic()-t,1),flush=True)
 out=pd.DataFrame(plans)
 dest=R if limit==200 else L
 save(pd.DataFrame(bench),'proxy_benchmarks',dest)
 save(out,'proxy_plans',dest)
 print(out[(out.rep>0)&out.positive].groupby(['proxies','menu'])[['two','three']].sum())
if __name__=='__main__':
 run(int(sys.argv[1]) if len(sys.argv)>1 else 200)
