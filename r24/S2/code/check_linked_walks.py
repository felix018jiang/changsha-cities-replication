"""Reconstruct conditional local exposure and test failures on independent opportunity unions."""
from common import *
from check_portable import verify,decode,close
from independent_bound import one
from scipy.sparse import load_npz
def run():
 base=V/'profiles' if (V/'profiles').is_dir() else D/'profiles'
 sites=read('linked_locations',D)
 audit=read('linked_walks',dtype={'codes':str}).set_index('scope')
 grid=read('linked_origins').set_index('scope')
 nc=read('Nanchang_links',D).query('linked and group=="April roster"')
 obs=read('county_assessments',D).query("quarter=='2026Q2'").set_index('site')
 wh=read('wuhan_attendance').set_index('id')
 assert not sites.record.duplicated().any() and len(sites)==18
 row=sites.set_index('record')
 selected=set(nc.record)
 limited=set(nc[nc.specific_address].record)
 lost={s for s in selected if 'not operating' in obs.loc[s].state}
 w=set(read('Wuhan_links',D).query("linked").record)
 assert len(w)==5 and all(wh.approved_visits.loc[u]>0 for u in w)
 names=read('cohort_matches').query('city=="Xiangtan" and scope=="final"')
 assert len(names)==4 and names.same_day.eq(True).all()
 claims={'July out':lost,'July out with address':lost&limited,
   'Approved volume':w,'May openings':set(names.reported_label)}
 assert set(audit.index)==set(grid.index)==set(claims)
 shocks={}
 for label,codes in claims.items():
  f=audit.loc[label];g=grid.loc[label]
  t=row.loc[sorted(codes)]
  assert (t.city==f.city).all() and (t.region==f.area).all() and (t.region_index==f.region_index).all()
  assert len(t)==f.named and f.withhold==(label.startswith('July out'))
  locations=set()
  for i,a in t[t.location.notna()].groupby('location'):
   if not f.withhold or len(a)==a.members.iloc[0]:locations.add(int(i))
  assert locations==set(decode(f.codes)) and f.locations==len(locations)
  stem=f.city+'_rural'
  A=load_npz(base/(stem+'_cover.npz'))
  with np.load(base/(stem+'.npz')) as z:
   p=z['mass'][:,int(f.region_index)]
   allres=z['mass'][:,-3:].sum(1)
  z0=A[:,sorted(locations)].getnnz(axis=1)>0
  z1=A[:,sorted(set(range(A.shape[1]))-locations)].getnnz(axis=1)>0
  for key,v in {'named':len(codes),'locations':len(locations),'age60':p.sum(),'before':p[z0|z1].sum(),
      'near':p[z0].sum(),'only':p[z0&~z1].sum(),'municipal_near':allres[z0].sum(),
      'municipal_only':allres[z0&~z1].sum()}.items():
   close(f[key],v);close(g[key],v)
  close(f.before_pct,f.before/f.age60*100);close(f.only_of_covered,f.only/f.before*100)
  if f.withhold:
   close(f.remaining_pct,p[z1].sum()/p.sum()*100);shocks[label]=locations
  else:assert pd.isna(f.remaining_pct)
 tasks=read('linked_losses',dtype={'affected':str})
 batch=tasks.set_index(['rep','scope','menu','standard'])
 keep=read('linked_portfolios',dtype={'selected':str})
 portfolios=keep.set_index(['rep','scope','menu','standard'])
 trials=read('Nanchang_transfer_losses').set_index(['rep','menu','standard'])
 assert len(batch)==200*2*5*2 and batch.index.is_unique and portfolios.index.is_unique
 nplans=0;proof=[]
 def check(i,choices,A,weights,den,target,B,from_set,attained):
  nonlocal nplans
  for k in ['O','G','D','N','SD']:
   for rule in ['district_half','rural_half']:
    prev=trials.loc[i,k,rule]
    T=target.total_at_open_max*.9;r=target.rate_at_open_maximin*.5
    close(T,prev.target);close(r,prev.rate)
    for label,affected in shocks.items():
     key=(i,label,k,rule)
     record=batch.loc[key]
     removed=choices[k]&affected
     assert record.offered==len(choices[k]) and record.removed==len(removed) and set(decode(record.affected))==removed
     assert record.positive==prev.positive and record.initial==(prev.positive and bool(prev.initial))
     if not prev.positive:status='zero floor'
     elif not prev.initial:status='initial failure'
     elif not removed:status='unaffected'
     elif key in portfolios.index:
      status='retained';nplans+=1
      x=portfolios.loc[key]
      assert not set(decode(x.selected))&affected
      y=attained(x.selected,k,B,T,r,rule=='rural_half')
      close(x.total,y.total);close(x.minimum,y.district);close(x.rural,y.sub)
     else:
      status='lost'
      end=-2 if rule=='rural_half' else -3
      vals=np.column_stack([weights[:,:end],weights[:,-3:].sum(1)])
      reason,bound=one(A,choices[k]-removed,vals,np.r_[den[:end]*r/100,T],B)
      assert not prev.robust or len(removed)>1
      proof.append(dict(rep=i,scope=label,menu=k,standard=rule,method=reason,bound=bound))
     assert record.state==status and record.retained==(status in ('retained','unaffected'))
    assert batch.loc[(i,'July out',k,rule),'retained']<=batch.loc[(i,'July out with address',k,rule),'retained']
 verify('Nanchang','rural',callback=check)
 assert nplans==len(portfolios)
 report=read('linked_outcomes')
 assert len(report)==20 and not report.duplicated(['scope','menu','standard']).any()
 for r in report.itertuples():
  m=tasks[(tasks.scope==r.scope)&(tasks.menu==r.menu)&(tasks.standard==r.standard)]
  assert len(m)==200 and m.positive.sum()==r.positive and m.initial.sum()==r.initial
  assert r.exposed==(m.initial&(m.removed>0)).sum() and r.several==(m.initial&(m.removed>1)).sum()
  assert r.lost==m.state.eq('lost').sum() and r.retained==r.initial-r.lost
 save(pd.DataFrame(proof,columns=['rep','scope','menu','standard','method','bound']),'linked_failure_bounds')
 print('Linked geography and all',len(tasks),'assessments checked,',nplans,'responses,',len(proof),'failures')
if __name__=='__main__':run()
