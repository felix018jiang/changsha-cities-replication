"""Derive year assignments, admissions, maxima and responses independently of the generators."""
from common import *
from check_portable import close,decode
from scipy.sparse import load_npz
from independent_bound import one,BetterPlan
from upper_integer import solve
from functools import lru_cache
import sys,math

def run(city):
 base=V/'profiles' if (V/'profiles').is_dir() else D/'profiles'
 stem=city+'_rural'
 with np.load(base/(stem+'.npz')) as z:
  home=z['district'];mass=z['mass'];start=z['offset_G'];sites=z['groups_G']
 A=load_npz(base/(stem+'_cover.npz')).astype(int)
 J=load_npz(base/(stem+'_air.npz')).astype(int)
 assert J.shape==A.shape and (J.data==1).all()
 years=read(city+'_record_years',D)
 assert years.site.tolist()==list(range(A.shape[1]))
 assert (years['last']>=years['first']).all() and years.members.ge(1).all()
 assert (years.members.gt(1)|years['first'].eq(years['last'])).all()
 scenario=read(city+'_date_sets',dtype={'best_total':str,'best_minimum':str})
 lists=read(city+'_date_menus',dtype={'selected':str}).set_index(['member','cohort','menu'])
 trials=read(city+'_date_limits').set_index(['member','cohort','menu','promise'])
 parts=read(city+'_date_plans',dtype={'sites':str})
 plans={k:list(t.itertuples()) for k,t in parts.groupby(['member','cohort','menu','promise'])}
 assert len(scenario)==6 and len(lists)==30 and len(trials)==60 and trials.index.is_unique and lists.index.is_unique
 assert set(zip(scenario.member,scenario.cohort))=={(a,b) for a in ('first','last') for b in ('year2024','from2024','from2025')}
 log=[]
 for u in scenario.itertuples():
  years0=years[u.member]
  keep=(years0==2024 if u.cohort=='year2024' else years0>=int(u.cohort[-4:]))
  pool=set(years.site[keep]);assert len(pool)==u.candidates and len(years)-len(pool)==u.baseline
  assert len(set(home[list(pool)]))==u.from_districts
  n=len(pool)
  K=max(1,math.floor(46*n/284+.5));Q=max(1,math.floor(155*n/284+.5))
  assert K==u.openings and Q==u.reviews
  gap=A[:,np.flatnonzero(~keep)].getnnz(axis=1)==0
  benefit=mass*gap[:,None];den=benefit.sum(axis=0);d=len(den)-3
  assert u.districts==d
  close(u.uncovered,den[-3:].sum());close(u.rural,den[-3])
  by=J.T@benefit;score=by[:,-3:].sum(1)
  def order(group,s=score):return sorted(group,key=lambda j:(-s[j],j))
  def fill(initial):
   return set(initial)|set(order(pool-set(initial))[:Q-len(initial)])
  normal=set()
  for j in range(d):
   normal.update(v for v in order(pool,by[:,j])[:Q//d+int(j<Q%d)] if by[v,j]>0)
  reserve=math.floor(Q*den[-3]/den[-3:].sum()+.5)
  sparse=[v for v in order(pool,by[:,-3])[:reserve] if by[v,-3]>0]
  blocks=[]
  for j,(a,b) in enumerate(zip(start[:-1],start[1:])):
   unit=pool.intersection(sites[a:b])
   if unit:blocks.append((-max(score[v] for v in unit),j,unit))
  grouped=[v for _,_,unit in sorted(blocks) for v in order(unit)]
  assert set(grouped)==pool and len(grouped)==len(pool)
  expected=dict(O=pool,D=fill([]),N=fill(normal),G=set(grouped[:Q]),SD=fill(sparse))
  def covered(allowed):
   return benefit[A[:,sorted(allowed)].getnnz(axis=1)>0].sum(0)
  all_mass=covered(pool)
  assert (all_mass[:-3]>0).sum()==u.can_reach
  goal=.9*u.maximum;floor=.5*u.maximin
  assert (floor>1.e-7)==u.positive
  for name in ('best_total','best_minimum'):
   choice=set(decode(getattr(u,name)))
   assert len(choice)<=K and choice<=pool
   reached=covered(choice)
   if name=='best_total':close(u.maximum,reached[-3:].sum())
   else:close(u.maximin,(reached[:-3]/den[:-3]).min()*100,3.e-7)
  # Direct union bounds on the same released profiles. Integer coefficients rounded outward.
  def certify(code,menu,columns,weights,demands):
   try:proof,b=solve(A,columns,weights,demands,K,seconds=30)
   except RuntimeError:proof,b=one(A,columns,weights,demands,K)
   log.append(dict(member=u.member,cohort=u.cohort,menu=menu,claim=code,method=proof))
  total=benefit[:,-3:].sum(1)
  certify('maximum','O',pool,total[:,None],np.array([u.maximum+1.e-4]))
  certify('maximin','O',pool,np.column_stack([benefit[:,:-3],total]),np.r_[den[:-3]*(u.maximin+5.e-7)/100,0])
  for k,names in expected.items():
   code=(u.member,u.cohort,k)
   row=lists.loc[code]
   assert names==set(decode(row.selected))
   served=covered(names)
   assert row.districts==(served[:-3]>0).sum()
   close(row.rural_reach,served[-3]);close(row.urban_reach,served[-1])
   close(row.rural_pct,float(prop(served[-3],all_mass[-3])));close(row.centre_pct,float(prop(served[-1],all_mass[-1])))
   for h in ('district','rural'):
    key=(*code,h)
    trial=trials.loc[key];answers=plans.pop(key,[])
    assert trial.n==len(answers)
    if not u.positive:
     assert pd.isna(trial.initial) and pd.isna(trial.survives) and not answers
     continue
    assert trial.initial==bool(answers)
    needed=names.copy()
    nf=d+int(h=='rural')
    for j,record in enumerate(answers):
     opened=set(decode(record.sites))
     assert j==record.step and opened and len(opened)<=K and opened<=names
     gain=covered(opened)
     close(gain[-3:].sum(),record.total)
     close(100*(gain[:-3]/den[:-3]).min(),record.rate,3.e-7)
     close(100*gain[-3]/den[-3],record.rural,3.e-7)
     assert record.total+3.e-5>=goal and (100*gain[:nf]/den[:nf]+2.e-7>=floor).all()
     needed&=opened
    assert trial.survives==(not needed)
    if trial.survives:assert pd.isna(trial.failed)
    else:
     if trial.initial:assert int(trial.failed) in needed
     else:assert pd.isna(trial.failed)
     remaining=names-{int(trial.failed)} if trial.initial else names
     bounds=np.r_[den[:nf]*floor/100,goal]
     method,_=one(A,remaining,np.column_stack([benefit[:,:nf],total]),bounds,K)
     log.append(dict(member=u.member,cohort=u.cohort,menu=k,claim=h+('_loss' if trial.initial else '_initial'),method=method))
 assert not plans
 print(city,len(trials),'checks,',len(parts),'portfolios,',len(log),'upper bounds')
 save(pd.DataFrame(log),city+'_date_verified')
if __name__=='__main__':
 for city in sys.argv[1:]:run(city)
