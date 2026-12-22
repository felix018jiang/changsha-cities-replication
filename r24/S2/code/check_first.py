"""Offline checks on the duplicated-page diagnostic and its final counterparts."""
from common import *
import sys
def run(city):
 if city=='Changsha':return
 d=read('first_pass_diagnostic').query('city==@city')
 a=read('directory_timing').set_index('city').loc[city]
 b=read('directory_pages').query('city==@city')
 g=read(city+'_walk_geography').query("scenario=='walk' and radius==720").set_index('group')
 assert len(d)==6 and len(b)==a.page_reads
 assert not d.duplicated(['snapshot','group']).any()
 assert d.groupby('snapshot').n_identifiers.nunique().max()==1
 assert d.listed.eq(a.displayed).all() and d.n_identifiers.max()==a.recovered
 for x in d.itertuples():
  row=g.loc[x.group]
  assert abs(x.weight-row.weight)<.0001
  assert abs(x.reached/x.weight*100-x.coverage)<.00001
  if x.reached>0:assert abs(x.exactly_one/x.reached*100-x.sole)<.00001
  assert x.sha256 and b.iloc[int(x.n_pages)-1].utc==x.last_utc
  assert x.n_identifiers>=x.positions and x.n_pages<=a.page_reads
  if x.snapshot=='final':
   assert x.sha256==a.sha256 and x.n_pages==a.page_reads and x.positions==a.sites
   assert abs(x.reached-row.reached)<.0001
  if x.group=='Rural':assert x.maximum_if_unknown_rural+1.e-6>=x.coverage
  if x.group=='Urban centre':assert x.minimum_with_short_links-1.e-6<=x.coverage
 print(city,'Verified initial and final listing denominators')
if __name__=='__main__':
 for c in sys.argv[1:] or META:run(c)
