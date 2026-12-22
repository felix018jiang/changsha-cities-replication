"""Minimum changes to district nominations before two correlated departures."""
from common import *
from withdrawals import data,context,splits,menus,groups,ids,encode,BUDGET,TOL
from minimum import matrix,master
from paired_losses import test
from time import monotonic
import argparse
def solve(c,cols,previous,w,req,plans):
 mask=np.isin(cols,list(previous))
 common=set.intersection(*plans)
 while common:
  lost=min(common)
  ok=mask&(cols!=lost)
  try:
   js,hit,value=c.model.solve(BUDGET,ok,floor=list(zip(w,req)),minimum=True,site_cost=np.isin(cols,list(common)).astype(float))
  except RuntimeError as e:
   if 'infeasible' not in str(e).lower():raise
   return (lost,),[]
  plan=set(cols[js])
  assert lost not in plan and plan<=previous
  plans.append(plan);common&=plan
 pair,complete,_,_=test(c,cols,previous,w,req,plans.copy())
 return pair,complete
def run(start=1,end=200,seconds=120.):
 snapshot=read('paired_losses',dtype={'pair':str}).set_index(['rep','promise','menu'])
 capable=snapshot.reset_index().query('menu=="open" and both')
 possible=set(zip(capable.rep,capable.promise))
 first=read('nominated_minimum_cost').set_index(['rep','promise'])
 choices={k:[ids(y) for y in f.sites] for k,f in read('paired_plans',dtype={'sites':str}).groupby(['rep','promise','menu'])}
 ref=read('withdrawal_cases').set_index(['rep','promise','menu']);t=monotonic()
 z=read('smod_weights',D).rural.to_numpy()
 x=data();out=[];proofs=[];trace=[]
 def record(folder):
  for name,rows in [('changes',out),('proof',proofs),('steps',trace)]:
   if rows:save(pd.DataFrame(rows),'pair_revision_'+name,folder)
 for i,h in splits():
  if not start<=i<=end or i not in set(capable.rep):continue
  c=context(x,h);cols=np.flatnonzero(h)
  old=menus(c,c.cap)['nominated'];original=set(cols[old])
  H,den=groups(c)
  use=(x.foot.getnnz(axis=1)>0)&(c.z>0)
  for tag in ('two','rural'):
   if (i,tag) not in possible:continue
   key=dict(rep=i,promise=tag)
   a=snapshot.loc[(i,tag,'nominated')]
   p=ref.loc[(i,tag,'nominated')]
   improved=snapshot.loc[(i,tag,'revised')]
   w=H if tag=='two' else np.vstack([H,z[use]])
   need=den if tag=='two' else np.r_[den,z[c.z>0].sum()]
   weights=np.vstack([w,c.w]);req=np.r_[p.rate*need/100,p.target]
   prior=0 if a.one else int(first.loc[(i,tag)].new_names)
   base=0 if a.both else prior+1
   steps=[];lb=base;detail='one plus one'
   if a.both:
    detail='already protected'
    result=choices[i,tag,'nominated']
   else:
    assert not improved.both
    result=choices[i,tag,'open']
    parts=matrix(c,list(zip(weights,req)),old)
    cut=tuple(sorted(ids(improved.pair)))
    assert len(cut)==2
    while True:
     assert cut not in steps
     steps.append(cut)
     count,added,answers=master(cols,parts,steps,len(cols),seconds)
     code='|'.join(encode(v) for v in steps)
     trace.append(dict(**key,step=len(steps),scenarios=code,lower=count,names=encode(added or [])))
     if count>lb:lb=count;detail='restricted losses'
     if added is None:break
     assert len(added)==count
     cut,plans=solve(c,cols,original|added,weights,req,answers)
     if cut is None:
      result=plans
      assert lb==count
      break
     assert len(cut) in (1,2) and not any(set(cut)<=set(x) for x in steps)
     print('cut',i,tag,len(steps),count,encode(cut),flush=True)
   union=set.union(*result)
   assert len(union)<=c.cap
   keep=union.copy()
   for j in np.argsort(-c.score,kind='stable'):
    if len(keep)==c.cap:break
    if old[j]:keep.add(cols[j])
   assert len(keep)==c.cap and lb<=len(keep-original)
   for j,choice in enumerate(result):proofs.append(dict(**key,step=j,sites=encode(choice)))
   out.append(dict(**key,names=c.cap,original_safe=a.both,one_cost=prior,simple=base,lower=lb,two_cost=len(keep-original),
         exact=lb==len(keep-original),bound=detail,scenarios='|'.join(encode(v) for v in steps),used=len(union),plans=len(result),list_code=encode(keep)))
   print(i,tag,prior,lb,len(keep-original),len(steps),round(monotonic()-t,1),flush=True)
   record(L)
 if start==1 and end==200:
  assert len(out)==len(possible)
  record(R)
  print(pd.DataFrame(out).groupby(['promise','two_cost','exact']).size())
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('--start',type=int,default=1);p.add_argument('--end',type=int,default=200)
 p.add_argument('--seconds',type=float,default=120.)
 a=p.parse_args();run(a.start,a.end,a.seconds)
