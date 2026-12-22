"""Offline checks of municipal registers, opportunity profiles and two-sided bounds.
The original street and cell tests are in source_processing/check_stress.py.
"""
from common import *
import sys,math
from scipy.sparse import load_npz
def close(a,b,tol=8.e-5):assert abs(a-b)<tol,(a,b)
def run(city):
 lookup=read('directory_timing').set_index('city').loc[city]
 areas=read(city+'_directory_by_code')
 n=int(lookup.displayed);p=int(lookup.sites)
 assert n==areas.expected.sum() and areas.collected.sum()==lookup.recovered and areas.located.sum()==lookup.located
 assert np.all(areas.expected>=areas.collected) and np.all(areas.collected>=areas.located)
 assert n>=lookup.recovered>=.95*n and p<=lookup.located<=lookup.recovered
 sub=areas[areas.expected>0]
 close(lookup.min_zone_recovery_pct,100*(sub.collected/sub.expected).min())
 assert len(sub)==lookup.positive_zones and sub.expected.eq(sub.collected).sum()==lookup.complete_zones
 if city!='Changsha':
  data=read('directory_pages').query('city==@city')
  assert len(data)==lookup.page_reads and data.returned.sum()==lookup.rows_returned
  assert data.utc.iloc[0]==lookup.from_utc and data.utc.iloc[-1]==lookup.to_utc
  assert set(data[data.kind=='city'].total)=={n}
  reg=data[data.kind=='district'].groupby('code')
  assert reg.total.nunique().eq(1).all()
  assert reg.total.first().to_dict()==areas.set_index('code').expected.to_dict()
 else:
  assert p==1084 and n==1156
  f=R/'Changsha_refresh.csv'
  if f.exists():
   z=read('Changsha_refresh').set_index('code')
   old=z.loc[4301];assert old.november==n
   assert (z.drop(index=4301).sum()==old).all()
   assert z.checked.ge(z.matched).all()
   assert z.december.sub(z.november).eq(z.difference).all()
 geo=read(city+'_walk_geography').query("scenario=='walk' and radius==720").set_index('group')
 stem=D/'profiles'/(city+'_rural')
 A=load_npz(str(stem)+'_cover.npz');J=load_npz(str(stem)+'_air.npz')
 with np.load(str(stem)+'.npz',allow_pickle=False) as z:mass=z['mass']
 assert A.shape==J.shape==(len(mass),p)
 for k,v in {'Rural':mass[:,-3],'All':mass[:,-3:].sum(1)}.items():
  a=geo.loc[k]
  close(v.sum(),a.weight);close(v[A.getnnz(axis=1)>0].sum(),a.reached)
  close(v[A.getnnz(axis=1)==1].sum(),a.one)
  close(a.coverage_pct,100*a.reached/a.weight)
  if a.reached>0:close(a.single_pct,100*a.one/a.reached)
 rural=mass[:,-3]
 direct=rural[J.getnnz(axis=1)>0].sum()
 charges=read(city+'_loss_bound',D).assigned.to_numpy()
 assert len(charges)==p and (charges[:-1]>=charges[1:]).all() and min(charges)>=0
 audit=read(city+'_stress_audit').set_index('allowance')
 cases=read(city+'_registration_stress')
 counts=read('scale_statements');official=counts.loc[counts.city.eq(city)]
 supplements={'reported' if r.main else 'earlier rural':r.count for r in official.itertuples()}
 assert len(supplements)==len(official)==(2 if city=='Nanchang' else 1)
 expected={'recovered':0,'directory':n-p,'plus 10%':n-p+math.ceil(.1*n),'plus 25%':n-p+math.ceil(.25*n),'plus 100%':2*n-p}
 for kind,reported in supplements.items():
  expected[kind]=max(n,int(reported))-p
  expected[kind+' disjoint']=n-p+reported
 assert set(audit.index)==set(expected)==set(cases.scenario) and len(cases)==25+11*len(supplements)
 assert not cases.duplicated(['scenario','loss']).any()
 for x in cases.itertuples():
  event=audit.loc[x.scenario]
  assert x.listed==n and x.analysed==p and x.additional==event.additional
  assert x.additional==expected[x.scenario]
  close(event.rural_total,rural.sum());close(event.covered_direct,direct)
  if x.loss=='shortfall':close(x.removed,max(math.ceil(p/10),p-supplements[x.scenario]))
  else:close(x.removed,math.ceil(int(x.loss[:-1])*p/100) if x.loss.endswith('%') else int(x.loss=='single'))
  close(x.urban_total,geo.loc['Urban centre','weight'])
  close(x.urban_start,100*sum(charges)/x.urban_total)
  close(x.urban_lost_bound,sum(charges[:x.removed]))
  close(x.urban_lower,100*sum(charges[x.removed:])/x.urban_total)
  addition=event.additional*event['bound']+event.residual
  close(x.rural_start,100*direct/rural.sum())
  close(x.rural_upper,min(100,100*(direct+addition)/rural.sum()))
  close(x.gap_lower_pp,x.urban_lower-x.rural_upper)
  assert bool(x.ordered)==(x.gap_lower_pp>0)
 print(city,'Directory, population, option counts and bounds passed')
if __name__=='__main__':
 for city in sys.argv[1:] or list(META):run(city)
