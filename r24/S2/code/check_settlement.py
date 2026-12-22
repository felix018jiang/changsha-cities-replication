"""Independent coverage accounting for every settlement, nomination witness.
No optimisation package or production ranking function is imported here.
"""
from common import *
from collections import Counter
from functools import lru_cache
from scipy.sparse import csr_matrix
import time
def ids(text):
 if pd.isna(text) or text=='':return ()
 r=tuple(int(z) for z in str(text).split())
 assert len(set(r))==len(r)
 return r
def check(callback=None):
 import sys
 strong='--prove' in sys.argv
 if strong:from negative_check import certify
 caps=[]
 ds=OLD/'data';rs=OLD/'results'
 profiles=read('registry_720',ds,keep_default_na=False,dtype={'foot':str,'air':str})
 zc=read('areas',ds)
 gmap=dict(zip(zc.circle,zc.district))
 sites=read('strata',ds)
 assert sites.column.tolist()==list(range(566))
 targets=read('targets',ds)
 nms=targets.district.tolist()
 home=np.array([nms.index(gmap[h]) for h in profiles.circle])
 cid=pd.Index(zc.circle).get_indexer(profiles.circle)
 neigh=read('buffers_720',ds,keep_default_na=False,dtype={'candidates':str})
 assert (zc.circle==neigh.circle).all()
 support=[set(ids(a)) for a in neigh.candidates]
 m=len(profiles)
 def matrix(key):
  ass=[ids(t) for t in profiles[key]];edge=np.concatenate(ass).astype(int)
  return csr_matrix((np.ones(len(edge),int),edge,np.r_[0,np.cumsum([len(q) for q in ass])]),shape=(m,566))
 foot=matrix('foot');air=matrix('air')
 p=profiles.weight.values
 assert not profiles.meal.any()
 ordinary=~profiles[['care','day','park']].astype(bool).any(axis=1).values
 labs=read('settlement_weights',D);rank=read('ranked_weights',D);rural=read('smod_weights',D)
 for a in [labs,rank,rural]:np.testing.assert_allclose(a.weight,p,atol=1e-6,rtol=0)
 weights=pd.concat([labs.drop(columns='weight'),rank.drop(columns='weight'),rural.drop(columns='weight')],axis=1)
 assert (weights.values>=0).all() and (weights.values<=p[:,None]+1e-6).all()
 ex=pd.concat([read(k+'_joint',dtype={'minimum_sites':str,'maximum_sites':str}) for k in ['settlement','ranked','smod']])
 nom=read('nomination_choices',dtype={'admitted':str,'selected':str,'selected_extra':str})
 anchor=read('joint_benchmarks',rs).query("series=='filled'").set_index('rep')
 assert len(ex)==12800 and len(nom)==5600
 assert not ex.duplicated(['rep','menu','layer']).any() and not nom.duplicated(['rep','layer','k']).any()
 strata=sites.stratum.replace('Outside','outside')
 rng=np.random.default_rng(20261213)
 pieces=[(np.flatnonzero(strata==j),int(sites.loc[strata==j,'field_group'].sum())) for j in sorted(set(strata))]
 cases=read('withdrawal_cases',dtype={'indispensable_ids':str})
 plans=read('withdrawal_plans',dtype={'opened':str})
 assert len(cases)==1600
 proofs={k:list(g.itertuples()) for k,g in plans.groupby(['rep','menu','promise'])}
 revise=read('backup_cases',dtype={'reviewed':str})
 fallback={k:list(g.itertuples()) for k,g in read('backup_plans',dtype={'chosen':str}).groupby(['rep','menu','promise'])}
 later={k:list(g.itertuples()) for k,g in read('backup_after',dtype={'chosen':str}).groupby(['rep','menu','promise'])}
 market=cases.set_index(['rep','menu','promise'])
 checks=Counter()
 t0=time.monotonic()
 def close(a,b,tol=3.e-5):
  assert abs(a-b)<tol,(a,b)
  checks['scalar_equalities']+=1
 for rep in range(1,201):
  pool=sorted(int(idx) for vec,n in pieces for idx in rng.choice(vec,n,replace=False))
  u=set(pool);mask=np.ones(566,int);mask[pool]=0
  avail=(foot@mask)>0
  ind=ordinary&~avail
  den=np.bincount(home,weights=p*ind,minlength=7)
  orig=anchor.loc[rep]
  floor=orig.required_rate;T=orig.required_total
  miss=np.zeros(400,bool)
  for col in [*profiles[['care','day','park']].values.T,avail]:
   miss |= np.bincount(cid,weights=p*col,minlength=400)==0
  miss &= np.bincount(cid,weights=p,minlength=400)>0
  r0=set().union(*(s for s,b in zip(support,miss) if b))&u
  quota=len(r0);assert quota==orig.n_A==orig.n_B
  raw=quota*targets.meal_site_target.values
  slots=raw//targets.meal_site_target.sum()
  for j in sorted(range(7),key=lambda j:(-int(raw[j]%targets.meal_site_target.sum()),j))[:quota-int(slots.sum())]:slots[j]+=1
  def rankby(w):
   return sorted(pool,key=lambda c:(-w[c],c))
  val=air.T@(p*ind)
  order=rankby(val);by=np.array([air.T@(p*ind*(home==j)) for j in range(7)])
  groups=sorted([(-max(val[j] for j in s&u),h,s&u) for h,s in enumerate(support) if s&u],key=lambda r:r[:2])
  grouped=set()
  for _,h,s in groups:
   grouped.update(sorted(s-grouped,key=lambda j:(-val[j],j))[:quota-len(grouped)])
   if len(grouped)>=quota:break
  @lru_cache(None)
  def nominations(name,k):
   taken=set()
   for j,mn in enumerate(slots):
    local=[];priority=[]
    if k:
     v=air.T@(weights[name].values*ind*(home==j))
     priority=[col for col in rankby(v)[:min(mn,k)] if v[col]>0]
    local=priority+[v for v in rankby(by[j]) if v not in priority]
    taken.update(col for col in local[:mn] if by[j,col]>0)
   taken.update([v for v in order if v not in taken][:quota-len(taken)])
   return taken
  lists={'grouped':grouped,'addresses':set(order[:quota]),'nominated':nominations('',0),'open':u}
  @lru_cache(None)
  def union(choices):
   v=np.zeros(566,int);v[list(choices)]=1
   return ind&((foot@v)>0)
  def actual(choices,allowed):
   js=ids(choices)
   assert set(js)<=allowed and len(js)<=46
   sel=union(tuple(sorted(js)))
   checks['site_sets']+=1
   y=p[sel].sum();rate=100*np.bincount(home[sel],weights=p[sel],minlength=7)/den
   assert rate.min()>=floor-2.e-7
   return sel,y,rate.min()
  if callback is not None:
   callback(rep,pool,lists,foot,ind,home,p,den,weights.rural.values,quota,T,floor,actual)
   continue
  verdict={}
  for item in ex[ex.rep==rep].itertuples():
   allow=lists[item.menu];w=weights[item.layer].values
   expected=w[ind].sum()
   close(expected,item.den);close(w[union(tuple(sorted(allow)))].sum(),item.reviewed_ceiling)
   close(item.threshold,floor);close(item.total_t,T)
   assert item.original==orig[item.menu+'_joint']
   if item.original:
    for x,val0 in [(item.minimum_sites,item.minimum),(item.maximum_sites,item.maximum)]:
     sel,y,t=actual(x,allow)
     close(w[sel].sum(),val0)
     assert y>=T-3e-5
    assert item.extra_possible==(item.maximum+2.e-5>=floor*expected/100)
   verdict[item.layer,item.menu]=item.extra_possible
  for item in nom[nom.rep==rep].itertuples():
   allow=nominations(item.layer,item.k)
   assert len(allow)==quota and set(ids(item.admitted))==allow,(rep,item.layer,item.k)
   assert len(allow-lists['nominated'])==item.replaced
   if not item.k:assert item.settlement_joint==verdict[item.layer,'nominated']
   w=weights[item.layer].values;den0=w[ind].sum()
   close(den0,item.subset_denom)
   for detail,tot,r,total,extra in [(item.selected,item.total_at_floor,item.achieved_rate,item.joint,False),(item.selected_extra,item.total_extra,item.achieved_rate_extra,item.settlement_joint,True)]:
    if ids(detail):
     sel,y,minr=actual(detail,allow)
     if extra:minr=min(minr,100*w[sel].sum()/den0)
     close(y,tot);close(minr,r,3.e-7)
     assert total==(y+2.e-5>=T) and minr>=floor-2.e-7
    else:assert not total
   checks['reconstructed_lists']+=1
  for e in cases[cases.rep==rep].itertuples():
   rural=e.promise=='rural'
   allow=lists[e.menu];assert len(allow)==e.n_list
   assert e.feasible==(verdict['rural',e.menu] if rural else orig[e.menu+'_joint'])
   rows=proofs.get((rep,e.menu,e.promise),[])
   assert bool(rows)==e.feasible
   if not e.feasible:continue
   critical=set(ids(e.indispensable_ids))
   possible=set(allow);negative=set()
   for proof in rows:
    omitted=set() if pd.isna(proof.excluded) else {int(proof.excluded)}
    assert omitted<=allow
    if proof.status=='out_of_reach':
     mask=union(tuple(sorted(allow-omitted)))
     gains=100*np.bincount(home[mask],weights=p[mask],minlength=7)/den
     if rural:gains=np.r_[gains,100*weights.rural.values[mask].sum()/weights.rural.values[ind].sum()]
     assert gains.min()<floor
    elif proof.status!='too_few_sites':
     sel,y,r=actual(proof.opened,allow-omitted)
     if rural:r=min(r,100*weights.rural.values[sel].sum()/weights.rural.values[ind].sum())
     close(y,proof.attained_total);close(r,proof.rate_min,3.e-7)
     assert r+2.e-7>=floor and (y+2e-5>=T)==(proof.status=='joint')
    if proof.status=='joint':
     possible &= set(ids(proof.opened))
    else:
     assert omitted and omitted.isdisjoint(negative)
     negative |= omitted
     if strong and proof.status=='insufficient_total':
      cols0=weights.rural.values if rural else None
      need0=0. if cols0 is None else cols0[ind].sum()
      check=certify(foot,ind,p,home,need0,den,floor,T,cols0,allow-omitted,proof.attained_total)
      caps.append(dict(rep=rep,menu=e.menu,promise=e.promise,site=int(proof.excluded),**check))
   assert possible==critical==negative
   assert e.indispensable==len(critical) and e.robust==(not critical)
   checks['single_losses']+=len(allow)
   checks['essential_losses']+=len(critical)
   checks['withdrawal_records']+=len(rows)
  for rr in revise[revise.rep==rep].itertuples():
   k=(rep,rr.menu,rr.promise)
   main=market.loc[k]
   pool0=market.loc[(rep,'open',rr.promise)]
   a=lists[rr.menu]
   assert floor>0 and quota==rr.n_review
   assert rr.open_safe==pool0.robust and rr.prior==main.feasible and rr.prior_safe==main.robust
   answers=later.get(k,[])
   if main.feasible:
    lost=set(ids(main.indispensable_ids))-set(ids(pool0.indispensable_ids))
    assert lost=={int(i.missing) for i in answers}
   def witness(step,permitted):
    choice=set(ids(step.chosen))
    assert step.missing not in choice
    sel,y,mrate=actual(step.chosen,permitted)
    if rr.promise=='rural':mrate=min(mrate,100*weights.rural.values[sel].sum()/weights.rural.values[ind].sum())
    assert mrate+2.e-7>=floor and y+3.e-5>=T
    close(y,step.total);close(mrate,step.rate,3.e-7)
    return choice
   for step in answers:
    choice=witness(step,u)
    assert len(choice-a)==step.n_new
    checks['after_loss_witnesses']+=1
   if rr.certified:
    proposal=set(ids(rr.reviewed))
    assert proposal<=u and len(proposal)==quota
    assert len(proposal-a)==rr.new_names
    if rr.prior_safe:assert proposal==a
    else:
     avoid=proposal.copy();seen=set()
     assert len(fallback[k])==rr.n_plans
     for step in fallback[k]:
      choice=witness(step,proposal)
      assert len(choice-(a|seen))==step.n_new
      seen|=choice;avoid&=choice
      checks['backup_witnesses']+=1
     assert not avoid and len(seen)==rr.union and proposal-a==seen-a
    checks['certified_plans']+=1
    checks['certified_refusals']+=quota
  if rep%40==0:print(rep,round(time.monotonic()-t0,1),flush=True)
 if callback is not None:return
 checks.update(dict(split_pairs=200,settlement_rows=len(ex),nomination_rows=len(nom)))
 if strong:
  assert len(caps)==(plans.status=='insufficient_total').sum()
  save(pd.DataFrame(caps),'withdrawal_bounds')
  print(pd.DataFrame(caps).groupby('check').margin.agg(['size','min','median']).to_string())
 print(dict(checks))
 dump(dict(checks),V/'district_verification.json')
if __name__=='__main__':check()
