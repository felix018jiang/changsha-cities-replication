"""Prepare one invitation list which withstands every individual and locality supply loss."""
from common import *
from withdrawals import data,context,splits,menus,groups,ids,encode,BUDGET
from minimum import matrix,master
from time import monotonic
from argparse import ArgumentParser
def respond(c,cols,offer,goals,shocks,answers):
 # If a plan avoids the largest set, it avoids all of its subsets.
 plans=answers.copy()
 remaining=[s for s in shocks if all(s&p for p in plans)]
 while remaining:
  challenge=max(remaining,key=lambda q:len(offer&q))
  mask=np.isin(cols,list(offer-challenge))
  try:
   js,_,_=c.model.solve(BUDGET,mask,floor=goals,minimum=True,
     site_cost=np.isin(cols,list(set.union(set(),*remaining))).astype(float)*(BUDGET+1)+1.)
  except RuntimeError as e:
   if 'infeasible' not in str(e).lower():raise
   return tuple(sorted(challenge)),[]
  plan=set(cols[js]);assert plan<=offer-challenge
  plans.append(plan);remaining=[s for s in remaining if s&plan]
 for i in range(len(plans)-1,-1,-1):
  others=plans[:i]+plans[i+1:]
  if others and all(any(not p&s for p in others) for s in shocks):plans=others
 return None,plans

def run(seconds):
 start=monotonic()
 tags=read('supply_tags',D)
 units=[set(v.site) for _,v in tags.query("central").groupby("locality")]
 previous=read('supply_cases').query('group=="central"').set_index(['rep','promise','menu'])
 capable=previous.reset_index().query('menu=="open" and protected')
 possible=set(zip(capable.rep,capable.promise))
 oldcost=read('nominated_minimum_checked').set_index(['rep','promise'])
 upper=read('nominated_minimum_cost',dtype={'reviewed':str}).set_index(['rep','promise'])
 base=read('matched_stability').set_index(['rep','promise','menu'])
 known={k:[ids(y) for y in f.sites] for k,f in read('matched_replies',dtype={'sites':str}).query('status=="joint"').groupby(['rep','promise','menu'])}
 extra={k:[ids(y) for y in f.chosen] for k,f in read('nominated_minimum_proof',dtype={'chosen':str}).groupby(['rep','promise'])}
 rural=read('smod_weights',D).rural.values
 x=data();out=[];proof=[];trace=[]
 def store(folder):
  for k,v in [('changes',out),('proof',proof),('steps',trace)]:
   if v:save(pd.DataFrame(v),'supply_revision_'+k,folder)
 for i,h in splits():
  if i not in set(capable.rep):continue
  c=context(x,h);cols=np.flatnonzero(h)
  old=menus(c,c.cap)['nominated'];original=set(cols[old]);H,den=groups(c)
  use=(x.foot.getnnz(axis=1)>0)&(c.z>0)
  for tag in ('two','rural'):
   if (i,tag) not in possible:continue
   key=dict(rep=i,promise=tag)
   p=base.loc[i,tag,'nominated']
   w=H if tag=='two' else np.vstack([H,rural[use]])
   need=den if tag=='two' else np.r_[den,rural[c.z>0].sum()]
   goals=list(zip(w,p.rate*need/100))+[(c.w,p.total)]
   parts=matrix(c,goals,old)
   useful=set(cols[parts[0]])
   shocks=[g&useful for g in units if g&useful]
   shocks+=[{j} for j in sorted(useful-set.union(set(),*shocks))]
   prior=0 if p.robust else int(oldcost.loc[(i,tag)].changes)
   warm=original if p.robust else ids(upper.loc[i,tag].reviewed)
   seed=known[i,tag,'nominated'] if p.robust else extra[i,tag]
   cut,plans=respond(c,cols,warm,goals,shocks,seed)
   assert (cut is None)==previous.loc[i,tag,'revised'].protected
   cost=prior;steps=[]
   while cut is not None:
    assert cut not in steps
    steps.append(cut)
    lower,new,answers=master(cols,parts,steps,len(cols),seconds)
    if new is None:
     print('timeouts',i,tag,lower,flush=True)
     lower,new,answers=master(cols,parts,steps,len(cols),seconds*5.)
    assert new is not None,(i,tag,steps)
    cost=max(prior,lower)
    trace.append(dict(**key,step=len(steps),scenarios='|'.join(encode(s) for s in steps),lower=lower,added=encode(new)))
    cut,plans=respond(c,cols,original|new,goals,shocks,answers)
   union=set.union(*plans);keep=union.copy()
   assert len(keep)<=c.cap
   for j in np.argsort(-c.score,kind='stable'):
    if len(keep)==c.cap:break
    if old[j]:keep.add(cols[j])
   assert len(keep)==c.cap and len(keep-original)==cost
   for j,plan in enumerate(plans):proof.append(dict(**key,step=j,sites=encode(plan)))
   out.append(dict(**key,names=c.cap,one_cost=prior,warm=not steps,cost=cost,additional=cost-prior,
         scenarios='|'.join(encode(q) for q in steps),used=len(union),plans=len(plans),list_code=encode(keep)))
   print(i,tag,prior,cost,len(steps),round(monotonic()-start,2),flush=True)
   if len(out)%5==0:store(L)
 assert len(out)==len(possible)
 store(R)
 print(pd.DataFrame(out).groupby(['promise','warm','additional']).size())
if __name__=='__main__':
 p=ArgumentParser();p.add_argument('--seconds',type=float,default=120.)
 run(p.parse_args().seconds)
