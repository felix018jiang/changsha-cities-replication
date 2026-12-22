"""Verify joint-supply scenarios from the original residential rows and grouping flags."""
from common import *
from independent_bound import one
from check_stability import matrix
from check_settlement import ids
from collections import Counter,defaultdict
def check():
 cases=read('supply_cases')
 trial=read('supply_trials',dtype={'sites':str,'removed':str},keep_default_na=False)
 trial_index={tuple(k):t.set_index('locality') for k,t in trial.groupby(['rep','promise','menu','group'])}
 eligible=read('paired_losses').query('one').set_index(['rep','promise','menu'])
 q=read('matched_stability',dtype={'list_code':str}).query('positive').set_index(['rep','promise','menu'])
 rev=read('nominated_minimum_cost',dtype={'reviewed':str}).set_index(['rep','promise'])
 sites=read('supply_tags',D).set_index('site')
 assert sites.Zuojiatang.sum()==21 and sites.central.sum()==142 and (sites.commissioned&sites.central).sum()==76
 assert set(zip(cases.rep,cases.promise,cases.menu,cases.group))=={(*k,s) for k in eligible.index for s in ('commissioned','central')} and len(cases)==2*len(eligible)
 s=read('registry_720',OLD/'data',keep_default_na=False,dtype={'foot':str})
 distr=read('targets',OLD/'data').district.tolist()
 loc=read('areas',OLD/'data').set_index('circle').loc[s.circle,'district'].map(distr.index).values
 a=matrix(s.foot,566);z=s[['care','day','park','meal']].sum(axis=1).values==0
 rural=read('smod_weights',D)
 np.testing.assert_allclose(rural.weight,s.weight,rtol=0,atol=2.e-6)
 counts=Counter();failed=[]
 for i,group in cases.groupby('rep'):
  pool=set(ids(q.loc[i,'two','open'].list_code))
  active=z&(a[:,sorted(set(range(566))-pool)].getnnz(axis=1)==0)
  weights=s.weight.values*active
  districts=np.column_stack([weights*(loc==k) for k in range(len(distr))])
  proved=set();negative={}
  for row in group.itertuples():
   h=row.promise;m=row.menu;typ=row.group
   old=q.loc[i,h,'nominated' if m=='revised' else m]
   offer=set(ids(rev.loc[i,h].reviewed if m=='revised' and not old.robust else old.list_code))
   assert offer<=pool and len(offer)==old.n_review and row.pairs==eligible.loc[i,h,m].both
   weight=districts if h=='two' else np.column_stack([districts,rural.rural.values*active])
   demand=np.r_[weight.sum(0)*old.rate/100,old.total]
   weight=np.column_stack([weight,weights])
   units=defaultdict(set)
   for j in offer:
    if sites.central[j] and (typ=='central' or sites.commissioned[j]):units[sites.locality[j]].add(j)
   targets={k:v for k,v in units.items() if len(v)>=2}
   assert row.multiple==len(targets) and row.largest==max(map(len,targets.values()),default=0)
   prefix=(i,h,m,typ)
   if targets:
    records=trial_index.pop(prefix)
    assert records.index.is_unique and set(records.index)==set(targets)
   misses=0;focus=False;size=0
   for k,v in targets.items():
    x=records.loc[k]
    assert v==set(ids(x.removed)) and x.offers==len(v)
    local=bool(sites.Zuojiatang[next(iter(v))])
    assert local==x.focus
    if local:size=len(v)
    remain=offer-v
    if x.success:
     witness=set(ids(x.sites))
     assert 0<len(witness)<=46 and witness<=remain
     key=(h,tuple(sorted(witness)))
     if key not in proved:
      hit=a[:,sorted(witness)].getnnz(axis=1)>0
      assert (weight[hit].sum(axis=0)+3.e-5>=demand).all()
      proved.add(key)
     counts['recalculated']+=1
    else:
     assert not x.sites and not (row.pairs and len(v)<=2)
     key=(h,tuple(sorted(remain)))
     if key not in negative:negative[key]=one(a,remain,weight,demand,46)
     why,bound=negative[key]
     failed.append(dict(rep=i,promise=h,menu=m,group=typ,locality=k,why=why,bound=bound))
     counts[why]+=1;misses+=1
     if local:focus=True
   assert (row.groups_failed,row.focus_lost,row.focus,row.protected)==(misses,focus,size,not misses)
 assert not trial_index
 t=cases.assign(both=cases.pairs&cases.protected,exposed=cases.multiple>0,local=cases.focus>0).groupby(['promise','menu','group']).agg(one=('rep','size'),exposed=('exposed','sum'),protected=('protected','sum'),pairs=('pairs','sum'),both=('both','sum'),local=('local','sum'),focus_lost=('focus_lost','sum')).reset_index()
 pd.testing.assert_frame_equal(t,read('supply_summary'),check_dtype=False)
 for (i,h),v in cases.groupby(['rep','promise']):
  ref=v.set_index(['menu','group'])
  for m in v.menu.unique():
   assert ref.loc[(m,'central'),'protected']<=ref.loc[(m,'commissioned'),'protected']
   assert ref.loc[(m,'central'),'focus_lost']==ref.loc[(m,'commissioned'),'focus_lost']
   for tag in ('central','commissioned'):
    assert ref.loc[(m,tag),'protected']<=ref.loc[('open',tag),'protected']
 save(pd.DataFrame(failed,columns=['rep','promise','menu','group','locality','why','bound']),'supply_verified')
 print(len(cases),'screens',len(trial),'challenges',counts)
if __name__=='__main__':check()
