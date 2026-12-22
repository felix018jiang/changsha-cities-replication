"""Recount first contacts from the independently checked invitation sequences."""
from common import *
from fractions import Fraction
from statistics import median
from collections import defaultdict
import sys
def verify(city):
 units=read('coordination_units',D).query('city==@city')
 assert units.site.tolist()==list(range(len(units)))
 if city=='Circles':
  x=read('supply_tags',D).set_index('site')
  assert units.unit.tolist()==x.loc[units.site,'locality'].tolist()
 else:
  root=V/'profiles' if (V/'profiles').is_dir() else D/'profiles'
  with np.load(root/(city+'_rural.npz')) as f:
   i,j=f['offset_locality'],f['groups_locality']
   for g in range(len(i)-1):
    assert sorted(j[i[g]:i[g+1]])==units.loc[units.unit.eq(g),'site'].tolist()
 source=read(city+'_depth',dtype={'order_code':str})
 checked=read(city+'_depth_audit').set_index(['rep','goal','menu'])['first']
 lookup={};counts=defaultdict(list)
 for s in source.itertuples():
  seq=list(map(int,s.order_code.split()))
  assert len(set(seq))==s.pool==len(seq)
  assert checked.at[(s.rep,s.goal,s.menu)]==s.first
  lookup[s.rep,s.goal,s.menu]=seq[:s.first]
 codes=dict(zip(units.site,units.unit));unknown=set(units.loc[units.district_only,'site'])
 data=read(city+'_contact_cases')
 rule={'as_recorded','distinct'} if unknown else {'as_recorded'}
 assert set(data.treatment)==rule and len(data)==source.menu.ne('D').sum()*len(rule)
 assert not data.duplicated(['rep','goal','menu','treatment']).any()
 for a in data.itertuples():
  def pair(menu):
   x=lookup[a.rep,a.goal,menu];seen={}
   for k,site in enumerate(x):
    label=-1-site if a.treatment=='distinct' and site in unknown else codes[site]
    seen.setdefault(label,k+1)
   return len(x),len(seen)
  i,m=pair('D');j,n=pair(a.menu)
  assert (a.individual,a.places_d,a.first,a.places)==(i,m,j,n)
  assert (a.delta_sites,a.delta_places)==(j-i,n-m)
  if (j,n)==(i,m):name='same'
  elif i<=j and m<=n:name='individual dominates'
  elif j<=i and n<=m:name='alternative dominates'
  elif j>i:name='more sites fewer areas'
  else:name='fewer sites more areas'
  assert name==a.comparison
  if name.endswith(('areas',)):
   p=Fraction(j-i,m-n)
   assert p>0 and i+p*m==j+p*n and abs(float(p)-a.tie_ratio)<1.e-7
  else:assert pd.isna(a.tie_ratio)
  for w in (0,1,5):assert getattr(a,'difference_'+str(w))==(j+n*w)-(i+m*w)
  counts[a.treatment,a.goal,a.budget,a.menu].append(name)
 sums=read(city+'_contact_summary')
 assert len(sums)==len(counts)
 for b in sums.itertuples():
  l=counts[b.treatment,b.goal,b.budget,b.menu]
  assert len(l)==b.n and l.count('same')==b.equal and l.count('individual dominates')==b.d_better and l.count('alternative dominates')==b.alt_better
  assert l.count('more sites fewer areas')==b.save_places and l.count('fewer sites more areas')==b.save_sites
  r=data[(data.treatment==b.treatment)&(data.goal==b.goal)&(data.budget==b.budget)&(data.menu==b.menu)]
  more=r[r.comparison.eq('more sites fewer areas')]
  if len(more):assert np.isclose(median(more.tie_ratio),b.median_ratio)
  for k in ('first','individual','places','places_d'):
   assert median(r[k])==getattr(b,'alternative' if k=='first' else k)
  for w in (0,1,5):
   score=r['first']+w*r.places-(r.individual+w*r.places_d)
   assert (score>0).sum()==getattr(b,'more_'+str(w)) and (score<0).sum()==getattr(b,'less_'+str(w))
 print(city,len(data),'valid pairs',flush=True)
if __name__=='__main__':
 for city in sys.argv[1:] or ['Circles',*META]:verify(city)
