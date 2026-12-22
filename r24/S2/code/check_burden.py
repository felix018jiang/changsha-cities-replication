"""Check overlap across the two route standards and bound burdens from above/below.
Replay response plans at absolute older targets, with no credit for baseline reclassification.
"""
from common import *
from check_portable import verify,decode,close
from collections import defaultdict
from scipy.sparse import load_npz,vstack
from independent_bound import one
from upper_integer import solve
import sys,time
def run(city):
 root=V/'profiles' if (V/'profiles').is_dir() else D/'profiles'
 stem=root/(city+'_matched_walks')
 near,far=[load_npz(str(stem)+s).astype(np.int32) for s in ['_near.npz','_far.npz']]
 with np.load(str(stem)+'.npz',allow_pickle=False) as z:mass=z['mass'];home=z['district']
 assert (near.minimum(far)!=near).nnz==0 and near.shape==far.shape==(len(mass),len(home))
 # The near and far neighbourhoods have to reproduce the released 720 and 960 profiles
 # after forgetting the other distance. Matched rows may contain several origin cells.
 def sums(A,weights):
  A=A.tocsr();A.sort_indices()
  dic=defaultdict(lambda:np.zeros(mass.shape[1]))
  for j,w in enumerate(weights):
   dic[tuple(A.indices[A.indptr[j]:A.indptr[j+1]])]+=w
  return dict(dic)
 for spec,test in [('rural',near),('rural960',far)]:
  mk=root/(city+'_'+spec)
  with np.load(str(mk)+'.npz',allow_pickle=False) as z:
   assert np.array_equal(z['district'],home)
   old=sums(load_npz(str(mk)+'_cover.npz'),z['mass'])
  new=sums(test,mass)
  assert set(old)==set(new)
  np.testing.assert_allclose([new[i] for i in old],list(old.values()),atol=1e-5,rtol=1.e-11)
 assert ((far-near).getnnz(axis=1)[mass[:,-2:].sum(1)>1.e-8]==0).all()
 g=read(city+'_walk_burden',dtype={'selection':str}).set_index(['rep','menu'])
 losses=read(city+'_policy_losses',dtype={'list_code':str}).set_index(['rep','menu'])
 old=read(city+'_rural_siting').query("menu=='O'").set_index('rep')
 f=R/(city+'_policy_replies.csv')
 replies={} if not f.exists() else {key:[decode(p) for p in q.selection] for key,q in read(f.stem,dtype={'selection':str}).groupby(['rep','menu'])}
 assert g.index.is_unique
 seen=set();cases=[];cert=[];t0=time.monotonic()
 rules=('O','N','SD','SN','RN','D','G')
 joint=vstack([near,far],format='csr')
 def visit(i,choices,A,w,den,target,B,output,attained):
  mask=np.ones(len(home),int);mask[list(choices['O'])]=0
  short_active=near@mask==0;long_active=far@mask==0
  assert not (long_active&~short_active).any()
  orig=old.loc[i];prior=mass[short_active].sum(0)
  close(prior[-3],orig.gap_sparse);close(prior[-3:].sum(),orig.denominator)
  np.testing.assert_allclose(mass[long_active].sum(0),den,rtol=1.e-11,atol=1.e-5)
  target1=np.r_[orig.total_required,prior[:-2]*orig.rate_required/100.]
  target2=np.r_[target.total_required,den[:-2]*target.rate_required/100.]
  u=mass*long_active[:,None]
  gifts=np.column_stack([u[:,-3:].sum(1),u[:,:-2]])
  local=u[:,-3]
  zero=np.zeros_like(gifts)
  # The final zero requirement is paired with all positive weights to keep all non-empty rows.
  rewards=np.vstack([np.column_stack([local,zero,local]),np.column_stack([np.zeros(len(u)),gifts,gifts[:,0]])])
  for k in rules:
   decision=losses.loc[i,k]
   pair=bool(target.positive_floor and orig.positive_floor)
   state=dict(city=city,rep=i,menu=k,old_positive=orig.positive_floor,positive=target.positive_floor,paired=pair,
        base_newly_counted=prior[-3]-den[-3],old_minimum=target1[-1],new_minimum=target2[-1],old_total=target1[0],new_total=target2[0],
        stricter=bool(np.all(target2>=target1-1e-7)),initial=decision.initial,robust=decision.robust,
        saved=0,satisfies_old=0,old_initial_proved=None,old_loss_proved=None)
   key=i,k
   assert set(decode(decision.list_code))==choices[k]
   if pair:
    common=set(choices[k])
    for plan in replies.get(key,[]):
     have=far[:,list(plan)].getnnz(axis=1)>0
     actual=gifts[have].sum(0);assert (actual+4.e-5>=target2).all()
     state['saved']+=1
     if (actual+4.e-5>=target1).all():
      state['satisfies_old']+=1
      common.intersection_update(plan)
    state['old_initial_proved']=state['satisfies_old']>0
    state['old_loss_proved']=not common
    assert not state['old_loss_proved'] or decision.robust
    if state['stricter']:
     assert state['old_initial_proved']==decision.initial and state['old_loss_proved']==decision.robust
   cases.append(state)
   if k not in ('O','N','SD') or not target.positive_floor or not decision.initial:continue
   seen.add(key);row=g.loc[key]
   assert row.city==city and row.after_loss==decision.robust
   plan=decode(row.selection);assert len(plan)<=B and set(plan)<=choices[k]
   reached=attained(row.selection,k,B,target2[0],target.rate_required,True)
   within=near[:,list(plan)].getnnz(axis=1)>0
   anywalk=far[:,list(plan)].getnnz(axis=1)>0
   quick=local[within].sum();all_rural=local[anywalk].sum()
   close(quick,row.near_max);close(all_rural,row.long_reached)
   close(target2[-1],row.rural_target);close(target.rate_required,row.rate);close(target2[0],row.total_target);close(reached.total,row.total_reached)
   assert row.near_suffices==(quick>=target2[-1])
   close(row.min_excess,max(0.,target2[-1]-quick-1.e-4));close(row.min_share_pct,100*row.min_excess/target2[-1])
   bound=np.r_[quick+1.e-4,target2,0.]
   # Reverse the stacking order and try the direct continuous dual and integer formulation first.
   try:how,up=one(joint,choices[k],rewards,bound,B,seconds=3.)
   except RuntimeError:how,up=solve(joint,choices[k],rewards,bound,B,seconds=75.)
   cert.append(dict(city=city,rep=i,menu=k,method=how,upper=up))
  if i%25==0:print(city,i,len(seen),round(time.monotonic()-t0,2),flush=True)
 verify(city,'rural960',callback=visit)
 assert seen==set(g.index)
 z=pd.DataFrame(cases);save(z,city+'_prior_headcounts')
 if cert:save(pd.DataFrame(cert),city+'_burden_proofs')
 out=[]
 for k in rules:
  data=z[(z.menu==k)&z.positive];pair=data[data.paired]
  # Empty sets are kept separate from known failures.
  v={a:int(data[a].eq(True).sum()) for a in ['initial','robust']}
  info=dict(city=city,menu=k,positive=len(data),paired=len(pair),**v,
        joint_old=pair.old_initial_proved.eq(True).sum(),loss_old=pair.old_loss_proved.eq(True).sum(),
        earlier_pair=pair.initial.eq(True).sum(),earlier_robust=pair.robust.eq(True).sum(),
        more_demanding=pair.stricter.sum(),old_target=pair.old_minimum.median(),new_target=pair.new_minimum.median())
  if k in ('O','N','SD'):
   h=g[g.index.get_level_values(1)==k]
   assert len(h)==v['initial']
   flex=h.loc[h.min_share_pct.gt(0)]
   info.update(near_enough=h.near_suffices.eq(True).sum(),needs_long=len(flex),
       median_all=h.min_share_pct.median(),median_limited=flex.min_share_pct.median(),
       lower_people=h.min_excess.median(),min_all=h.min_share_pct.min(),max_all=h.min_share_pct.max())
  out.append(info)
 sumtab=pd.DataFrame(out)
 save(sumtab,city+'_burden_summary')
 print(sumtab[['menu','paired','initial','robust','joint_old','loss_old','needs_long','median_all']].to_string(index=False))
if __name__=='__main__':
 for k in sys.argv[1:]:run(k)
