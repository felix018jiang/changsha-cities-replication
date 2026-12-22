"""Reconstruct reviews from released profiles. Verify every reported portfolio without optimisation.
The script does not import the optimisation, ranking, drawing or profile-generation functions.
"""
from common import *
from scipy.sparse import load_npz
from types import SimpleNamespace
from collections import Counter
from functools import lru_cache
import math,sys,time
def decode(s):
 if pd.isna(s) or str(s).strip()=='':return ()
 a=tuple(map(int,str(s).split()))
 assert len(set(a))==len(a)
 return tuple(sorted(a))
def table(file):
 path=R/(file+'.csv')
 if not path.exists():return None
 fields=pd.read_csv(path,nrows=0).columns
 names={'selected','plan','min_plan','combined','three_plan'}
 frame=pd.read_csv(path,dtype={k:str for k in fields if k.endswith('_code') or k in names})
 return {int(i):list(t.itertuples(index=False)) for i,t in frame.groupby('rep')}
def close(x,y,tol=4.e-5):
 if pd.isna(x) and pd.isna(y):return
 assert abs(x-y)<tol,(x,y)
def verify(city,spec,root=None,callback=None):
 t0=time.monotonic()
 root=Path(root) if root else (V/'profiles' if (V/'profiles').exists() else D/'profiles')
 stem=city+'_'+spec
 nm=city if spec=='core' else stem
 with np.load(root/(nm+'.npz'),allow_pickle=False) as z:
  args={k:z[k] for k in z.files}
 assert not {'loc','x','y','locality'}&set(args)
 home=args['district'];mass=args['mass']
 A=load_npz(root/(nm+'_cover.npz')).astype(np.int32)
 J=load_npz(root/(nm+'_air.npz')).astype(float)
 n=len(home)
 assert A.shape==J.shape==(len(mass),n)
 np.testing.assert_allclose(mass[:,:-3].sum(1),mass[:,-3:].sum(1),atol=1e-5,rtol=1e-10)
 assert (mass>=0).all() and (A.data==1).all() and (J.data==1).all()
 pools=[np.flatnonzero(home==j) for j in sorted(set(home))]
 odd=[g for g,a in enumerate(pools) if len(a)%2]
 rng=np.random.default_rng(20261217+META[city][0])
 main=table(stem+'_siting');assert len(main)==200
 control=table(stem+'_controls')
 reserves=table(stem+'_reserve')
 capacities=table(stem+'_capacity')
 changes=table(stem+'_substitutions')
 margins=table(stem+'_frontier')
 optimum=table(stem+'_rate_witness')
 first=table(city+'_first_gain') if spec in ['walk','rural'] else None
 counts=Counter()
 for i in range(1,201):
  extra=set(rng.permutation(odd)[:math.ceil(len(odd)/2)])
  recalled=sorted(int(j) for z,g in enumerate(pools) for j in rng.choice(g,len(g)//2+int(z in extra),replace=False))
  base=np.ones(n,np.int32);base[recalled]=0
  active=(A@base==0)
  total=A.shape[1];b=len(recalled)
  assert b==(n+1)//2
  Q=max(1,math.floor(b*155/284+.5));B=max(1,math.floor(b*46/284+.5))
  weights=mass*active[:,None];den=weights.sum(0)
  scores=J.T@weights
  value=scores[:,-3:].sum(axis=1)
  rank=lambda c,v:sorted(c,key=lambda j:(-v[j],j))
  order=rank(recalled,value)
  cutoff=Q/len(recalled)
  def nominate(choices=(),local=True):
   avail=set(recalled)-set(choices);take=set(choices)
   if local:
    u,v=divmod(Q-len(take),len(den)-3)
    for x in range(len(den)-3):
     weight=scores[:,x]
     take.update(j for j in rank(avail,weight)[:u+int(x<v)] if weight[j]>0)
   for j in order:
    if len(take)==Q:break
    take.add(j)
   assert len(take)==Q
   return take
  own=set(recalled)
  choices={'O':own,'D':set(order[:Q]),'N':nominate()}
  for kind in (['G','G1','G3','buffer','shift','locality'] if control else ['G']):
   col=args['groups_'+kind]
   ix=args['offset_'+kind]
   blocks=[]
   for p,(u,v) in enumerate(zip(ix[:-1],ix[1:])):
    part=own.intersection(col[u:v])
    if part:blocks.append((-max(value[h] for h in part),p,part))
   keep=set()
   for a,k,part in sorted(blocks):
    keep.update(rank(part-keep,value)[:Q-len(keep)])
    if len(keep)==Q:break
   assert len(keep)==Q
   choices[kind]=keep
  if reserves or margins or first or spec in ('rural960','densitymatch','districtweights','districtunion','zone7','zoneouter','zonedraw'):
   quota=math.floor(Q*den[-3]/sum(den[-3:])+.5)
   sparse=[j for j in rank(recalled,scores[:,-3])[:quota] if scores[j,-3]>0]
   choices['SN']=nominate(sparse);choices['SD']=nominate(sparse,False)
   random=np.random.default_rng([20261217,META[city][0],i,1743]).choice(recalled,len(sparse),replace=False)
   choices['RN']=nominate(random)
  counts['menus']+=len(choices)
  # Independent unions on the original compressed rows.
  @lru_cache(None)
  def from_set(columns):
   x=np.zeros(n,np.int32)
   x[list(columns)]=1
   reached=A@x
   u=weights[reached>0].sum(0)
   return SimpleNamespace(freq=reached,z=u,total=u[-3:].sum(),district=float((100*u[:-3]/den[:-3]).min()),
      sub=100*u[-3]/den[-3] if den[-3]>0 else np.nan)
  def attained(s,rule,budget=B,goal=0.,rate=0.,third=False):
   q=decode(s)
   assert len(q)<=budget and set(q)<=choices[rule],(i,rule,budget,len(q))
   val=from_set(q)
   assert val.total+4.e-5>=goal and val.district+3.e-7>=rate
   if third:assert val.sub+3.e-7>=rate
   counts['portfolios']+=1
   return val
  def check_list(s,k):
   assert set(decode(s))==choices[k],(city,spec,i,k,sorted(set(decode(s))^choices[k])[:5])
   counts['lists_matched']+=1
  pooled=from_set(tuple(recalled))
  info={g.menu:g for g in main[i]}
  assert set(info)=={'G','N','D','O'}
  target=info['O']
  T=target.total_at_open_max;r=target.rate_at_open_maximin
  if callback is not None:
   callback(i,choices,A,weights,den,target,B,from_set,attained)
   continue
  for k,row in info.items():
   check_list(row.list_code,k)
   assert row.n_candidates==b and row.openings==B and row.n_reviewed==len(choices[k])
   close(den[-3:].sum(),row.denominator)
   close(row.total_required,.9*T);close(row.rate_required,.5*r,1e-7)
   hull=from_set(tuple(sorted(choices[k])))
   close(hull.total,row.list_weight);close(hull.district,row.rate_ceiling,3.e-7)
   for j,label in enumerate(['sparse','middle','dense']):
    pos=j-3
    exclusive=pooled.freq==1
    for f,a in [('gap',den[pos]),('pool',pooled.z[pos]),('list',hull.z[pos]),('only',weights[exclusive,pos].sum()),
        ('only_kept',weights[exclusive&(hull.freq>0),pos].sum())]:close(a,getattr(row,f+'_'+label))
   best=attained(row.best_code,k)
   close(best.total,row.max_total)
   assert row.max_total<=T+4.e-5
   if k=='O':close(best.total,T)
   if pd.notna(row.max_at_floor):
    hit=attained(row.solution_code,k,rate=.5*r)
    close(hit.total,row.max_at_floor);close(hit.district,row.actual_rate,3e-7);close(hit.sub,row.actual_sparse_rate,3e-7)
    assert row.joint==(hit.total+3.e-5>=.9*T)
   else:assert not row.joint
   if row.guarantee:
    assert row.joint
    hit=attained(row.extra_code,k,goal=.9*T,rate=.5*r,third=True)
    close(hit.total,row.sparse_witness_total)
   counts['siting_rows']+=1
  assert info['O'].joint or not any(u.joint for u in info.values())
  assert info['O'].guarantee or not any(u.guarantee for u in info.values())
  if optimum:
   for g in optimum[i]:
    v=attained(g.selected,g.menu,rate=g.optimum)
    close(v.district,g.optimum,4.e-7);close(v.total,g.total)
    close(g.optimum,info[g.menu].max_rate)
    counts['rate_rows']+=1
  if control:
   assert len(control[i])==21
   for row in control[i]:
    k=row.menu
    assert row.k==len(choices[k]) and row.openings==B
    close(row.required_rate,row.floor_fraction*r);close(row.required_total,row.total_fraction*T)
    if pd.notna(row.max_at_floor):
     v=attained(row.selected,k,rate=row.required_rate)
     close(v.total,row.max_at_floor)
     assert (v.total+3e-5>=row.required_total)==row.two
    else:assert not row.two
    if pd.notna(row.three) and row.three:
     assert row.two
     attained(row.combined,k,goal=row.required_total,rate=row.required_rate,third=True)
    counts['control_rows']+=1
  if reserves:
   assert len(reserves[i])==8
   for g in reserves[i]:
    check_list(g.list_code,g.menu)
    assert g.reserved==quota and g.filled==len(sparse)
    assert g.replaced==len(choices[g.menu]-choices[g.compare])
    close(g.target,T*g.total_fraction);close(g.rate,r*g.floor_fraction,1e-7)
    if pd.notna(g.max_at_floor):
     v=attained(g.selected,g.menu,rate=g.rate)
     close(v.total,g.max_at_floor)
     assert g.two==(v.total+3e-5>=g.target)
    else:assert not g.two
    if pd.notna(g.three) and g.three:
     assert g.two and g.open_three
     attained(g.three_plan,g.menu,goal=g.target,rate=g.rate,third=True)
    counts['reserve_rows']+=1
  if capacities:
   s=capacities[i][0]
   if pd.notna(s.min_open):
    val=attained(s.selected,'O',s.min_open,s.goal,s.district_requirement,True)
    assert len(decode(s.selected))==s.min_open
    close(val.total,s.achieved_total)
    if s.positive:assert (s.min_open<=B)==target.guarantee
   if changes:
    for g in changes.get(i,[]):
     attained(g.selected,'O',g.permitted,s.goal,s.district_requirement,True)
     assert len(set(decode(g.selected))-choices[g.menu])==g.min_substitutions
     assert g.permitted==max(s.min_open,B)
     counts['substitution_rows']+=1
   counts['opening_rows']+=1
  if first:
   for g in first[i]:
    if g.promise not in (['district','sparse'] if spec=='walk' else ['rural']):continue
    k=g.menu;check_list(g.list_code,k)
    if pd.notna(g.least_positive):
     first_plan=attained(g.min_plan,k,int(g.least_positive))
     assert first_plan.district>0 and (g.promise=='district' or first_plan.sub>0)
     assert len(decode(g.min_plan))==g.least_positive
    else:
     h=from_set(tuple(sorted(choices[k])))
     assert h.district==0 or (g.promise!='district' and h.sub==0)
    if pd.notna(g.joint_n):
     v=attained(g.plan,k,int(g.joint_n),g.target)
     assert len(decode(g.plan))==g.joint_n and v.district>0 and (g.promise=='district' or v.sub>0)
     close(v.total,g.achieved)
    counts['first_rows']+=1
  if margins:
   assert len(margins[i])==7
   for g in margins[i]:
    check_list(g.list_code,g.menu)
    if not g.success:assert g.maximum+3.e-5<g.target
    else:
     reach=attained(g.selected,g.menu,goal=g.target,rate=g.rate,third=True)
     close(min(reach.district,reach.sub),g.rate,3.e-7)
     close(g.total,reach.total)
     assert g.rate<=g.upper+2.1e-6 and g.upper<=g.ceiling+2.e-6
     if g.complete:assert g.upper-g.rate<=2.1e-6
     if not g.complete:counts['intervals']+=1
    counts['frontier_rows']+=1
  if i%50==0:print(city,spec,i,round(time.monotonic()-t0,1),flush=True)
 if callback is not None:return
 counts['repetitions']=200
 print(dict(counts),flush=True)
 dump(dict(counts),V/(stem+'_replication.json'))
if __name__=='__main__':
 for k in sys.argv[2:] or ['walk','age','core','rural']:verify(sys.argv[1],k)
