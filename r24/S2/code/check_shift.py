"""Offline check of the two direct-distance bounds from anonymous distance histograms."""
from common import *
import sys,math
def run(city):
 m=read(city+'_distance_mass').set_index('metres')
 assert list(m.index)==list(range(1442)) and (m[['rural','centre']]>=0).all().all()
 guide=read(city+'_walk_geography').query("scenario=='direct' and radius==720").set_index('group')
 for tag,name in [('rural','Rural'),('centre','Urban centre')]:
  assert abs(math.fsum(m[tag])-guide.at[name,'weight'])<.0002
  assert abs(math.fsum(m.loc[:720,tag])-guide.at[name,'reached'])<.0002
 t=read(city+'_displacement').set_index('error')
 assert set([0,50,100,200,400]).issubset(t.index)
 assert t.overlap_at.nunique()==1
 first=int(t.overlap_at.iloc[0])
 assert t.loc[first,'gap']<=0 and (first==0 or t.loc[first-1,'gap']>0)
 for k,r in t.iterrows():
  a=100*math.fsum(m.loc[0:720-k,'centre'])/math.fsum(m.centre)
  b=100*math.fsum(m.loc[0:720+k,'rural'])/math.fsum(m.rural)
  np.testing.assert_allclose([r.centre_lower,r.rural_upper,r.gap],[a,b,a-b],rtol=1.e-9,atol=1.e-8)
 f=read(city+'_street_fit').iloc[0]
 assert f.n==jsonload(L/(city+'_directory.json') if (L/(city+'_directory.json')).exists() else V/(city+'_directory.json'))['distinct']
 assert f.direct_shorter+f.inverse_shorter<=f.n
 assert all(0<=k<=f.n for k in [f.direct_under_100,f.inverse_under_100])
 print(city,len(t),'displacement checks passed')
if __name__=='__main__':
 for city in sys.argv[1:] or META:run(city)
