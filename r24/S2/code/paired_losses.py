"""Two simultaneous refusals before selection. Use any pair hitting every known portfolio as a challenge."""
from common import *
from withdrawals import data,context,splits,menus,groups,ids,encode,BUDGET,TOL
from collections import defaultdict
from time import monotonic
import argparse

def challenges(plans):
 # Every defeating pair hits the first plan. If it contains u there,
 # its partner must occur in all plans which avoid u.
 ans=set()
 for u in min(plans,key=len):
  other=[a for a in plans if u not in a]
  assert other
  for v in set.intersection(*other):ans.add(tuple(sorted((u,v))))
 return ans
def reduce_plans(plans):
 # Remove portfolios whose absence would leave an alternative for every pair.
 for j in range(len(plans)-1,-1,-1):
  rest=plans[:j]+plans[j+1:]
  if rest and not set.intersection(*rest) and not challenges(rest):plans=rest
 return plans
def test(c,cols,allowed,w,req,plans):
 available=np.isin(cols,list(allowed))
 # A plan kept from the one-refusal test is a valid response to many pairs.
 def check(plan):
  assert plan and plan<=allowed and len(plan)<=BUDGET
  hit=c.model.reach(np.flatnonzero(np.isin(cols,list(plan))))
  assert (w[:,hit].sum(1)+3.e-5>=req).all()
 for p in plans:check(p)
 pairs=challenges(plans)
 if not pairs:return None,reduce_plans(plans),'certified',0
 # First try pairs that remove the most weight from a group's full reach.
 # Actual infeasibility is then rechecked on all residential rows.
 a=c.model.a[:,available]
 names=cols[available]
 degree=np.diff(a.indptr)
 full=w[:,degree>0].sum(1)
 unique=(a.T@(w.T*(degree==1)[:,None]))
 single={j:q for j,q in zip(names,unique)}
 both=defaultdict(lambda:0.)
 for k in np.flatnonzero(degree==2):
  pair=tuple(sorted(names[a.indices[a.indptr[k]:a.indptr[k+1]]]))
  if pair in pairs:both[pair]=both[pair]+w[:,k]
 def rank(pair):
  u,v=pair
  upper=full-single[u]-single[v]-both.get(pair,0.)
  return np.min(upper/req),upper[-1],u,v
 constraints=list(zip(w,req))
 trials=0
 while pairs:
  pair=min(pairs,key=rank)
  if rank(pair)[0]<1-1.e-7:
   return pair,[],'reach',trials
  ok=available&~np.isin(cols,list(pair))
  # Favour replies which avoid as many sites as possible from unresolved pairs.
  use={x for uv in pairs for x in uv}
  cost=np.array([float(j in use) for j in cols])
  trials+=1
  try:
   js,hit,score=c.model.solve(BUDGET,ok,floor=constraints,minimum=True,site_cost=cost)
  except RuntimeError as e:
   if 'infeasible' not in str(e).lower():raise
   return pair,[],'joint',trials
  found=set(cols[js])
  check(found)
  assert not set(pair)&found
  plans.append(found)
  pairs={(u,v) for u,v in pairs if u in found or v in found}
 assert not challenges(plans)
 return None,reduce_plans(plans),'certified',trials
def run(start=1,end=200):
 t=monotonic()
 frame=read('matched_stability',dtype={'list_code':str}).query('positive').set_index(['rep','promise','menu'])
 res=read('matched_replies',dtype={'sites':str})
 valid={k:[ids(y) for y in f.sites] for k,f in res[res.status=='joint'].groupby(['rep','promise','menu'])}
 rev=read('nominated_minimum_cost',dtype={'reviewed':str}).set_index(['rep','promise'])
 alt={k:[ids(y) for y in f.chosen] for k,f in read('nominated_minimum_proof',dtype={'chosen':str}).groupby(['rep','promise'])}
 x=data();w=read('smod_weights',D).rural.to_numpy()
 out=[];proof=[]
 def record(folder):
  save(pd.DataFrame(out),'paired_losses',folder)
  if proof:save(pd.DataFrame(proof),'paired_plans',folder)
 for i,h in splits():
  if not start<=i<=end or (i,'two','open') not in frame.index:continue
  c=context(x,h);menu=menus(c,c.cap);cols=np.flatnonzero(h)
  H,den=groups(c)
  use=(x.foot.getnnz(axis=1)>0)&(c.z>0)
  for tag in ('two','rural'):
   a=frame.loc[(i,tag,'open')]
   W0=H if tag=='two' else np.vstack([H,w[use]])
   D0=den if tag=='two' else np.r_[den,w[c.z>0].sum()]
   weights=np.vstack([W0,c.w]);req=np.r_[a.rate*D0/100,a.total]
   memory={}
   for name in ('open','grouped','addresses','nominated','revised'):
    k='nominated' if name=='revised' else name
    z=frame.loc[(i,tag,k)]
    allowed=set(cols[menu[k]])
    assert ids(z.list_code)==allowed
    plans=valid.get((i,tag,k),[])
    feasible=bool(z.initial);survives=bool(z.robust)
    state='fails at one' if feasible else 'initial failure'
    if name=='revised' and not survives:
     if not a.robust:continue
     cost=rev.loc[(i,tag)]
     assert cost.exact and cost.new_names>=1
     allowed=ids(cost.reviewed)
     assert len(allowed)==c.cap
     plans=alt[i,tag]
     feasible=survives=True
    info=dict(rep=i,promise=tag,menu=name)
    pair=None;check=[];trials=0
    if survives:
     key=frozenset(allowed)
     if key in memory:
      pair,check,state=memory[key]
     else:
      pair,check,state,trials=test(c,cols,allowed,weights,req,plans.copy())
      memory[key]=pair,check,state
    union=set().union(*check)
    enough=(len(union)<=c.cap) if check else False
    if state=='certified':
     assert not set.intersection(*check) and len(check)>=3
     for step,choose in enumerate(check):proof.append(dict(**info,step=step,sites=encode(choose)))
    out.append(dict(**info,initial=feasible,one=survives,both=state=='certified',state=state,
       pair=encode(pair or []),n_names=len(allowed),review_budget=c.cap,attempts=trials,plans=len(check),union=len(union),within=enough))
  if i%10==0:
   record(L)
   print(i,len(proof),round(monotonic()-t,1),flush=True)
 full=start==1 and end==200;record(R if full else L)
 cases=pd.DataFrame(out)
 tab=cases.groupby(['promise','menu']).agg(partitions=('rep','size'),initial=('initial','sum'),one=('one','sum'),both=('both','sum'),compact=('within','sum'),max_union=('union','max'),queries=('attempts','sum')).reset_index()
 print(tab.to_string(index=False),flush=True)
 if full:save(tab,'paired_summary')
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('--end',default=200,type=int)
 run(end=p.parse_args().end)
